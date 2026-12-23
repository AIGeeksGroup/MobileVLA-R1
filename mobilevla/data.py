"""Annotation and path handling without importing the model runtime."""
import json
import re
from pathlib import Path, PurePosixPath

from .actions import normalize_target, NAV_PROMPT, CONTROL_PROMPT, parse_answer, serialize_answer


def normalize_path(raw_path, root=None):
    path = PurePosixPath(str(raw_path).replace('\\', '/'))
    if root is None:
        return str(path)
    root_path = PurePosixPath(str(root).replace('\\', '/'))
    # Already-resolved paths must be idempotent.
    if path.is_relative_to(root_path):
        return str(path)
    parts = path.parts
    if 'scans' in parts:
        parts = parts[parts.index('scans') + 1:]
    elif parts and parts[0].endswith(':'):
        parts = parts[1:]
    elif path.is_absolute():
        raise ValueError(f'Absolute path {path} is outside {root_path}; use paths relative to the modality root')
    if '..' in parts:
        raise ValueError('Observation paths cannot escape their root')
    return str(root_path.joinpath(*parts))


def load_records(source):
    if source is None:
        raise ValueError('Annotation path is not configured; set the dataset environment variable')
    source = Path(source)
    if source.is_dir():
        source = source / 'annotations.json'
    with source.open(encoding='utf-8') as stream:
        if source.suffix == '.jsonl':
            records = [json.loads(line) for line in stream if line.strip()]
        else:
            records = json.load(stream)
    if isinstance(records, dict) and ("episodes" in records or "steps" in records):
        records = list(flatten_annotations(records))
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ValueError(f'{source} must contain a nonempty list of annotation records')
    return records


def record_target(record):
    if 'a' in record:
        text = record['a']
    else:
        reasoning = record.get('think') or ''
        answer = record.get('answer', record.get('action', record.get('action_label')))
        if answer is None:
            raise ValueError('Annotation requires an answer or action')
        if not isinstance(answer, str):
            answer = json.dumps(answer)
        text = f'<think>{reasoning}</think>\n<answer>{answer}</answer>'
    if not isinstance(text, str):
        text = json.dumps(text)
    return normalize_target(text, action_label=record.get('action_label'))


def policy_question(instruction, task):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Instruction is missing')
    if task == 'episode':
        return (f'You are a quadruped robot. Instruction: {instruction.strip()}\n'
                'Explain the episode-level plan in <think>...</think> and summarize the outcome in <answer>...</answer>.')
    if task not in ('navigation', 'control'):
        raise ValueError(f'Unsupported policy task: {task}')
    return f'You are a quadruped robot. Instruction: {instruction.strip()}\n' + (
        CONTROL_PROMPT if task == 'control' else NAV_PROMPT)


def sft_target(record):
    if record.get('task_type') == 'episode':
        text = record.get('a')
        if text is None:
            answer = record.get('answer')
            thought = record.get('think')
            if not isinstance(answer, str) or not isinstance(thought, str):
                raise ValueError('Episode samples need think and answer text')
            text = f'<think>{thought}</think>\n<answer>{answer}</answer>'
        pattern = re.compile(r'\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*', re.DOTALL)
        match = pattern.fullmatch(text)
        if not match or not all(x.strip() for x in match.groups()):
            raise ValueError('Episode target must contain nonempty think and answer blocks')
        return text, 'episode'
    text, parsed = record_target(record)
    return text, 'control' if parsed.velocity is not None else 'navigation'


def observation_question(question, token_types):
    names = {'rgb': 'RGB observations', 'depth': 'Depth maps', 'point': 'Point cloud observations'}
    chunks = []
    for token in ('rgb', 'depth', 'point'):
        count = token_types.count(token)
        if count:
            chunks.append(names[token] + ':\n' + '\n'.join(['<image>'] * count))
    if token_types != sorted(token_types, key=lambda x: ('rgb', 'depth', 'point').index(x)):
        raise ValueError('Observation tokens must be ordered RGB, depth, point')
    return '\n'.join(chunks + [question])


def resolve_depth_path(frame, image_root, depth_root, depth_format='png'):
    raw = PurePosixPath(str(frame).replace('\\', '/'))
    if image_root is not None:
        rgb_root = PurePosixPath(str(image_root).replace('\\', '/'))
        if raw.is_relative_to(rgb_root):
            raw = raw.relative_to(rgb_root)
    return str(Path(normalize_path(str(raw), depth_root)).with_suffix('.' + depth_format.lstrip('.')))


def frame_indices(length, count):
    """Uniform history with a repeated current frame for short sequences."""
    if min(length, count) < 1:
        raise ValueError("At least one frame is required")
    if count == 1:
        return [length - 1]
    return [min(length - 1, i * (max(length, count) - 1) // (count - 1)) for i in range(count)]


def flatten_annotations(parent):
    """Retain identifiers for an exact join to source observations and commands."""
    key = "episodes" if "episodes" in parent else "steps"
    fields = ("dataset", "task_name", "episode_id", "instruction", "task", "split")
    inherited = {k: parent[k] for k in fields if k in parent}
    if not isinstance(parent[key], list):
        raise ValueError(f"Expected a list under {key}")
    for row in parent[key]:
        if not isinstance(row, dict):
            raise ValueError("Each episode or step must be an object")
        if "split" in inherited and row.get("split", inherited["split"]) != inherited["split"]:
            raise ValueError("Conflicting parent and child split metadata")
        record = {**inherited, **row}
        if "steps" in record:
            yield from flatten_annotations(record)
            continue
        if "instruction" not in record and "task" in record:
            record["instruction"] = record["task"]
        record.setdefault("task_type", "episode" if key == "episodes" else "control")
        field = "output" if key == "episodes" else "cot_output"
        if field in record:
            record.setdefault("a", record.pop(field))
        yield record


def trajectory_key(record):
    def identifier(name):
        value = str(record.get(name, "")).strip()
        if not value or value == "None":
            raise ValueError(f"Missing trajectory identifier {name}")
        return str(int(value)) if value.isdecimal() else value
    return (identifier("task_name"), identifier("episode_id"),
            identifier("step_idx") if "step_idx" in record else None)


def trajectory_index(records):
    index = {}
    for row in records:
        key = trajectory_key(row)
        if key in index:
            raise ValueError(f"Duplicate trajectory key {key}")
        if row.get("split", "train") not in ("train", "training"):
            raise ValueError(f"Non-training trajectory {key}")
        index[key] = row
    return index


def align_trajectory(record, index):
    key = trajectory_key(record)
    if key not in index:
        raise ValueError(f"Missing observations or target for {key}")
    row = index[key]
    result = dict(record)
    frames = row.get("images", row.get("frames"))
    if frames is not None:
        result["images"] = frames
    if "step_idx" in record:
        # Never infer a command from the teacher's prose.
        velocity = row.get("velocity", row.get("command"))
        label = row.get("action_label", row.get("action"))
        if velocity is None or not label:
            raise ValueError(f"Expected velocity and action_label for {key}")
        command = velocity if isinstance(velocity, list) and len(velocity) == 12 else dict(velocity=velocity, action=label)
        parsed = parse_answer(json.dumps(command), legacy_control=True, action_label=label)
        thought = re.search(r"<think>(.*?)</think>", record.get("a", ""), re.DOTALL)
        reason = thought[1] if thought else record.get("think", "")
        result["a"] = f"<think>{reason}</think>\n<answer>{serialize_answer(parsed)}</answer>"
    return result
