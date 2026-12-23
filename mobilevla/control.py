"""Closed-loop evaluation and onboard parsing. Importing this module never moves a robot."""
import io
import math
import time
from collections import deque

from .actions import format_valid, parse_answer
from .data import frame_indices

TASKS = ("distinguish", "go_to", "go_avoid", "go_through", "crawl", "unload")


def decode_control(text):
    if not isinstance(text, str) or not format_valid(text, "control"):
        raise ValueError("Invalid reasoning or executable control command")
    return parse_answer(text)


def evaluate_quard(env, predict, episodes=25, horizon=500):
    """Environment adapter owns termination and the official task success predicate."""
    if min(episodes, horizon) < 1:
        raise ValueError("Invalid evaluation budget")
    scores = {}
    for task in TASKS:
        successes = invalid = 0
        for episode in range(episodes):
            obs = env.reset(task, episode)
            history = deque(maxlen=horizon)
            for _ in range(horizon):
                history.append(obs["rgb"])
                text = predict(obs, list(history))
                try:
                    action = decode_control(text)
                except ValueError:
                    invalid += 1
                    break
                obs, done, info = env.step(action.velocity, action.action)
                if done:
                    if not isinstance(info.get("success"), bool):
                        raise ValueError("Environment must report boolean terminal success")
                    successes += int(info["success"])
                    break
        scores[task] = dict(successes=successes, episodes=episodes, invalid=invalid, sr=successes / episodes)
    return {"tasks": scores, "average": sum(row["sr"] for row in scores.values()) / len(TASKS)}


def remote_prediction(url, observation, history, frames=8, timeout=30):
    """Send synchronized observations. Request raw text so decoding stays onboard."""
    import numpy as np
    import requests
    from PIL import Image

    files = []
    for i in frame_indices(len(history), frames):
        image = io.BytesIO()
        Image.fromarray(np.asarray(history[i], dtype=np.uint8)).save(image, format="PNG")
        files.append(("images", ("rgb.png", image.getvalue(), "image/png")))
    for field in ("depth", "points"):
        if field in observation:
            data = io.BytesIO()
            np.save(data, np.asarray(observation[field], dtype=np.float32), allow_pickle=False)
            files.append(("depth_maps" if field == "depth" else field,
                          (field + ".npy", data.getvalue(), "application/octet-stream")))
    response = requests.post(url.rstrip("/") + "/inference_batch", files=files, timeout=timeout,
                             data={"instruction": observation["instruction"], "task": "control",
                                   "do_sample": "false", "raw_only": "true"})
    response.raise_for_status()
    body = response.json()
    if not body.get("success"):
        raise RuntimeError(body.get("error", "Remote inference failed"))
    return body["response"]


def calibrated_cloud(lidar, lidar_to_camera, count=2048):
    """Transform synchronized LiDAR XYZ to the camera frame, then match training normalization."""
    import numpy as np
    xyz = np.asarray(lidar, dtype=np.float32)
    extrinsic = np.asarray(lidar_to_camera, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[-1] != 3 or extrinsic.shape != (4, 4):
        raise ValueError("Expected LiDAR N x 3 and a 4 x 4 extrinsic matrix")
    if not np.isfinite(extrinsic).all() or not np.allclose(extrinsic[-1], [0, 0, 0, 1]):
        raise ValueError("Invalid extrinsic matrix")
    xyz = xyz @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    xyz = xyz[np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)]
    if len(xyz) < 2:
        raise ValueError("Missing valid forward LiDAR returns")
    xyz = xyz[np.linspace(0, len(xyz) - 1, count, dtype=int)]
    return (xyz - xyz.mean(0)) / xyz.std(0).clip(min=1e-6)


def go2_client(interface, timeout):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    ChannelFactoryInitialize(0, interface)
    client = SportClient()
    client.SetTimeout(timeout)
    client.Init()
    return client


def run_go2(source, predict, client=None, *, limits, max_age, steps, hz=5):
    """source supplies calibrated observations, a live interlock and hardware watchdog.

    Without a client this is a dry run. Unsupported skills always stop the loop.
    """
    if len(limits) != 3 or steps < 1 or not all(math.isfinite(x) and x > 0 for x in (*limits, max_age, hz)):
        raise ValueError("Require positive finite time and motion bounds")
    history = deque(maxlen=steps)
    commands = []
    try:
        for _ in range(steps):
            start = time.monotonic()
            obs = source.observe()
            if obs is None:
                break
            obs = dict(obs)
            if "lidar" in obs:
                obs["points"] = calibrated_cloud(obs["lidar"], obs["lidar_to_camera"])
            if "depth" not in obs or "points" not in obs:
                raise ValueError("Expected synchronized depth and calibrated LiDAR")
            history.append(obs["rgb"])
            command = decode_control(predict(obs, list(history)))
            age = time.monotonic() - obs["monotonic_time"]
            if not 0 <= age <= max_age:
                raise TimeoutError("Stale or invalid observation timestamp")
            if command.action == "stop":
                commands.append(command)
                break
            if command.action not in ("go forward", "turn left", "turn right"):
                raise ValueError(f"Unsupported Go2 behavior: {command.action}")
            if any(abs(v) > limit for v, limit in zip(command.velocity, limits)):
                raise ValueError("Predicted velocity exceeds configured limits")
            if client is not None:
                if not source.motion_enabled() or not source.arm_watchdog(max_age - age):
                    raise RuntimeError("Motion interlock or independent stop watchdog unavailable")
                if client.Move(*command.velocity) != 0:
                    raise RuntimeError("Go2 rejected movement")
            commands.append(command)
            time.sleep(max(0, 1 / hz - (time.monotonic() - start)))
    finally:
        if client is not None:
            if client.StopMove() != 0:
                raise RuntimeError("Go2 did not confirm stop")
    return commands
