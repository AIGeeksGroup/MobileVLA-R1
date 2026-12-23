"""Deterministic final-answer parsing; no model or numerical-library imports."""
import ast
import json
import math
import re
from dataclasses import dataclass

ACTIONS = ("go forward", "turn right", "turn left", "stop", "jump", "dance", "hello", "stretch",
           "sit down", "stand up", "crawl", "unload")
STRUCTURE = re.compile(r"\s*<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\s*", re.DOTALL)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
NAV_PROMPT = ('Reason in <think>...</think>, then output <answer>move forward N cm</answer>, '
              '<answer>turn left N degree</answer>, <answer>turn right N degree</answer>, '
              'or <answer>stop</answer>. Put only the next action in the answer.')
CONTROL_PROMPT = ('Reason in <think>...</think>, then output <answer>{"velocity": [vx, vy, yaw], '
                  '"action": "label"}</answer>. Velocities must be finite numbers; action must be one of: '
                  + ', '.join(ACTIONS) + '.')

@dataclass(frozen=True)
class Action:
    action: str
    velocity: tuple = None
    amount: float = None
    unit: str = None


def canonical_action(value):
    if not isinstance(value, str):
        raise ValueError("Action label must be a string")
    label = value.strip().lower()
    label = {"move forward": "go forward", "forward": "go forward", "left": "turn left",
             "right": "turn right", "halt": "stop"}.get(label, label)
    if label not in ACTIONS:
        raise ValueError(f"Unknown action label: {value!r}")
    return label


def _velocity(values):
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("velocity must contain exactly three numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("velocity must contain finite numbers")
    return tuple(float(v) for v in values)


def parse_answer(text, *, legacy_control=False, action_label=None):
    """Parse only the answer, never keywords or numbers from reasoning.

    Legacy 12-number QUARD labels require a separately supplied discrete label.
    They are not silently interpreted as an action class.
    """
    if not isinstance(text, str):
        raise ValueError("Answer must be text")
    matches = ANSWER.findall(text)
    if len(matches) > 1:
        raise ValueError("Expected one answer block")
    content = matches[0].strip() if matches else text.strip()
    if '<' in content or '>' in content:
        raise ValueError("Malformed or unsupported answer tags")
    if content.startswith(('{', '[')):
        try:
            value = json.loads(content)
        except (ValueError, TypeError):
            try:
                value = ast.literal_eval(content)
            except (ValueError, SyntaxError) as exc:
                raise ValueError("Invalid control answer") from exc
        if isinstance(value, dict):
            return Action(canonical_action(value.get('action')), _velocity(value.get('velocity')))
        if isinstance(value, list) and len(value) == 4:
            return Action(canonical_action(value[3]), _velocity(value[:3]))
        if legacy_control and isinstance(value, list) and len(value) == 12 and action_label is not None:
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
                raise ValueError("Invalid legacy control values")
            return Action(canonical_action(action_label), _velocity(value[:3]))
        raise ValueError("Control answers require velocity and an explicit discrete action")
    match = re.fullmatch(r"(?:the next action is |is )?(move forward|go forward|turn left|turn right|stop|jump|dance|hello|stretch)(?:\s+(\d+(?:\.\d+)?)\s*(cm|degree|degrees))?\.?", content.lower())
    if not match:
        # A standalone label is accepted for navigation annotations.
        return Action(canonical_action(content))
    action, amount, unit = match.groups()
    action = canonical_action(action)
    amount = float(amount) if amount else None
    unit = 'degree' if unit in ('degree', 'degrees') else unit
    if amount is not None:
        if amount <= 0 or not math.isfinite(amount):
            raise ValueError("Action magnitude must be positive and finite")
        if (action == 'go forward' and unit != 'cm') or (action.startswith('turn ') and unit != 'degree') or action not in ACTIONS[:3]:
            raise ValueError("Invalid navigation magnitude/unit")
    return Action(action, amount=amount, unit=unit)


def format_valid(text, task):
    if not isinstance(text, str) or task not in ("control", "navigation"):
        return False
    match = STRUCTURE.fullmatch(text)
    if match is None or not match['think'].strip() or re.search(r'</?(think|answer)>', match['think'] + match['answer']):
        return False
    try:
        parsed = parse_answer(match['answer'])
        return (parsed.velocity is not None) if task == 'control' else (parsed.velocity is None and parsed.action in ACTIONS[:4])
    except ValueError:
        return False


def serialize_answer(parsed):
    if parsed.velocity is not None:
        return json.dumps({'velocity': list(parsed.velocity), 'action': parsed.action})
    label = 'move forward' if parsed.action == 'go forward' else parsed.action
    if parsed.amount is not None:
        label += f' {parsed.amount:g} {parsed.unit}'
    return label


def normalize_target(text, action_label=None):
    """Normalize legacy annotation wrappers without guessing missing labels."""
    reasoning = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    answer = ANSWER.search(text) or re.search(r'<action>(.*?)</action>', text, re.DOTALL)
    content = answer.group(1) if answer else text
    parsed = parse_answer(content, legacy_control=True, action_label=action_label)
    thought = reasoning.group(1).strip() if reasoning else ''
    return f'<think>{thought}</think>\n<answer>{serialize_answer(parsed)}</answer>', parsed


@dataclass(frozen=True)
class RewardConfig:
    velocity_scale: float = 1.0
    yaw_scale: float = 1.0
    movement_weight: float = 1.0
    action_weight: float = 1.0
    format_weight: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.velocity_scale, self.yaw_scale)):
            raise ValueError("Velocity and yaw scales must be finite and positive")
        weights = (self.movement_weight, self.action_weight, self.format_weight)
        if not all(math.isfinite(x) and x >= 0 for x in weights) or not any(weights):
            raise ValueError("Specify finite nonnegative weights with at least one active term")


def _direction(values, config):
    # Compute (vx/s_v, vy/s_v, yaw/s_w) in a common log scale to avoid overflow.
    scales = (config.velocity_scale, config.velocity_scale, config.yaw_scale)
    logs = [math.log(abs(x)) - math.log(scale) if x else -math.inf for x, scale in zip(values, scales)]
    peak = max(logs)
    if peak == -math.inf:
        return None
    scaled = [math.copysign(math.exp(v - peak), x) for v, x in zip(logs, values)]
    length = math.hypot(*scaled)
    return tuple(x / length for x in scaled)


def reward(response, target, task, config=RewardConfig()):
    """Eqs. 6–10 for control. Navigation matches the complete Habitat command."""
    if task not in ("control", "navigation") or (target.velocity is not None) != (task == "control"):
        raise ValueError("Target incompatible with reward task")
    invalid = dict(format=0.0, movement=0.0, action=0.0, total=0.0)
    try:
        predicted = parse_answer(response)
        if (predicted.velocity is None) != (target.velocity is None):
            return invalid
        if task == "navigation":
            action_r = float(_habitat_command(predicted) == _habitat_command(target))
        else:
            action_r = float(predicted.action == target.action)
    except ValueError:
        return invalid
    format_r = float(format_valid(response, task))
    movement = 0.0
    if task == "control":
        a, b = _direction(predicted.velocity, config), _direction(target.velocity, config)
        if a is None or b is None:
            movement = float(a == b)
        else:
            movement = max(-1.0, min(1.0, math.fsum(x * y for x, y in zip(a, b))))
    total = config.movement_weight * movement + config.format_weight * format_r + config.action_weight * action_r
    return dict(format=format_r, movement=movement, action=action_r, total=total)


def habitat_action(response):
    return _habitat_command(parse_answer(response))


def _habitat_command(parsed):
    if parsed.velocity is not None:
        raise ValueError('Habitat navigation requires a navigation answer, not velocity control')
    mapping = {'stop': 0, 'go forward': 1, 'turn left': 2, 'turn right': 3}
    if parsed.action not in mapping:
        raise ValueError('Action is not supported by Habitat navigation')
    quantum = 25 if parsed.action == 'go forward' else 15
    count = max(1, int(math.floor((parsed.amount or quantum) / quantum + 0.5)))
    return mapping[parsed.action], count
