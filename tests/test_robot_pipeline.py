"""Regression tests for trajectory data, rewards and robot control."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from mobilevla.actions import parse_answer, reward, RewardConfig
from mobilevla.control import TASKS, evaluate_quard, run_go2
from mobilevla.data import frame_indices, load_records, trajectory_index

ROOT = Path(__file__).resolve().parents[1]
ANSWER = '<think>Go</think><answer>[0.1,0,0,"go forward"]</answer>'


class RobotPipelineTests(unittest.TestCase):
    def test_velocity_and_yaw_have_separate_scales(self):
        config = RewardConfig(yaw_scale=2, movement_weight=.5, format_weight=0, action_weight=2)
        result = reward('<think>Go</think><answer>[1,0,1,"go forward"]</answer>',
                        parse_answer('[1,0,0,"go forward"]'), 'control', config)
        self.assertAlmostEqual(result["movement"], 1 / math.sqrt(1.25))
        self.assertAlmostEqual(result["total"], 2 + .5 / math.sqrt(1.25))
        for value in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                RewardConfig(velocity_scale=value)

    def test_nav_amount_changes_reward(self):
        target = parse_answer('turn left 15 degree')
        for angle, expected in ((15, 1), (90, 0)):
            text = f'<think>Turn</think><answer>turn left {angle} degree</answer>'
            self.assertEqual(reward(text, target, 'navigation')['action'], expected)
        self.assertEqual(reward(ANSWER, parse_answer('move forward 25 cm'), 'navigation')['total'], 0)

    def test_history(self):
        self.assertEqual(frame_indices(2, 5), [0, 1, 1, 1, 1])
        self.assertEqual(frame_indices(14, 4), [0, 4, 8, 13])
        self.assertEqual(frame_indices(7, 1), [6])

    def test_public_layout_conversion(self):
        episode = {"task_name": "gate", "episodes": [
            {"episode_id": "000001", "task": "crawl", "output": "<think>Plan</think><answer>Passed</answer>"}]}
        step = {"task_name": "gate", "episode_id": "000001", "instruction": "crawl",
                "steps": [{"step_idx": 0, "cot_output": "<think>Plan</think><answer>Some prose.</answer>"}]}
        key = {"task_name": "gate", "episode_id": 1, "images": ["one.png"]}
        control = dict(key, step_idx=0, velocity=[.2, 0, 0], action_label="go forward")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "index.json"
            manifest.write_text(json.dumps([key, control]))
            for task, source in (("episode", episode), ("control", step)):
                path, output = root / (task + ".json"), root / (task + ".jsonl")
                path.write_text(json.dumps(source))
                cmd = [sys.executable, "-B", "scripts/prepare_cot_annotations.py", "--input", str(path),
                       "--output", str(output), "--task", task]
                failure = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                self.assertIn("--trajectories", failure.stderr)
                subprocess.run(cmd + ["--trajectories", str(manifest)], cwd=ROOT, check=True, capture_output=True)
                row, = load_records(output)
                self.assertEqual(row["instruction"], "crawl")
                self.assertEqual(row["images"], ["one.png"])
                if task == "control":
                    self.assertEqual(parse_answer(row["a"]).velocity, (.2, 0., 0.))
                else:
                    self.assertIn("Passed", row["a"])
        with self.assertRaises(ValueError):
            trajectory_index([key, key])
        with self.assertRaises(ValueError):
            trajectory_index([dict(key, split="val_unseen")])

    def test_quard_uses_environment_outcome(self):
        env = Mock()
        env.reset.return_value = {"rgb": None}
        env.step.return_value = (None, True, {"success": True})
        results = evaluate_quard(env, lambda *_: ANSWER)
        self.assertEqual(len(results["tasks"]), 6)
        self.assertEqual(results["average"], 1.)
        self.assertEqual(env.step.call_count, len(TASKS) * 25)
        self.assertEqual(evaluate_quard(env, lambda *_: "invalid", episodes=1)["average"], 0.)

    def test_no_motion_on_failure_and_stop_on_exit(self):
        for age, enabled, text in [(10., True, ANSWER), (0., False, ANSWER), (0., True, "malformed"),
                                   (0., True, ANSWER.replace("0.1", "999"))]:
            client = Mock()
            client.StopMove.return_value = 0
            source = SimpleNamespace(observe=lambda: dict(rgb=0, depth=0, points=0, monotonic_time=time.monotonic()-age),
                                     motion_enabled=lambda: enabled, arm_watchdog=lambda age: True)
            with self.assertRaises((ValueError, RuntimeError, TimeoutError)):
                run_go2(source, lambda *_: text, client, limits=(1, 1, 1), max_age=.5, steps=1)
            client.Move.assert_not_called()
            client.StopMove.assert_called_once()

    def test_teacher_verification_requires_review_and_correct_action(self):
        from scripts.cot_engine import verify
        record = dict(task_type="control", answer=[.1, 0, 0, "go forward"], candidate=ANSWER,
                      safety_approved=True, manual_approved=True)
        self.assertEqual(verify(record, (1, 1, 1))["a"], ANSWER)
        for update in (dict(safety_approved=False), dict(manual_approved=False),
                       dict(answer=[.2, 0, 0, "go forward"])):
            with self.assertRaises(ValueError):
                verify(dict(record, **update), (1, 1, 1))
        with self.assertRaises(ValueError):
            verify(record, (.05, 1, 1))
