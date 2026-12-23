"""Optional teacher generation and independent review of labeled training trajectories."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobilevla.actions import format_valid, parse_answer, serialize_answer
from mobilevla.data import frame_indices, load_records, normalize_path, policy_question, record_target, sft_target


def generate(row, root, model):
    import requests
    from PIL import Image
    task = row["task_type"]
    prompt = policy_question(row["instruction"], task)
    if task != "episode":
        prompt += "\nExplain the following command and return it unchanged: " + serialize_answer(record_target(row)[1])
    context = {k: row[k] for k in ("history", "state", "outcome") if k in row}
    parts = [{"text": prompt + "\nContext: " + json.dumps(context, ensure_ascii=False)}]
    for key in ("images", "depth_images"):
        if key not in row:
            continue
        paths = row[key]
        parts.append({"text": key})
        for i in frame_indices(len(paths), min(len(paths), 8)):
            with Image.open(normalize_path(paths[i], root)) as image:
                buffer = io.BytesIO()
                image.save(buffer, "PNG")
            parts.append({"inline_data": {"mime_type": "image/png",
                                          "data": base64.b64encode(buffer.getvalue()).decode()}})
    res = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                        json={"contents": [{"role": "user", "parts": parts}]}, timeout=120)
    res.raise_for_status()
    output = res.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in output if not p.get("thought")).strip()


def verify(row, limits):
    task = row["task_type"]
    text = row["candidate"]
    if task == "episode":
        sft_target({"task_type": task, "a": text})
    else:
        if task not in ("navigation", "control") or not format_valid(text, task):
            raise ValueError("format")
        predicted = parse_answer(text)
        if predicted != record_target(row)[1]:
            raise ValueError("action mismatch")
        if task == "control":
            if not limits or any(abs(x) > limit for x, limit in zip(predicted.velocity, limits)):
                raise ValueError("missing or exceeded velocity limits")
    if row.get("safety_approved") is not True or row.get("manual_approved") is not True:
        raise ValueError("pending safety or manual review")
    result = dict(row, a=text)
    result.pop("candidate")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "verify"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--send-to-gemini", action="store_true")
    parser.add_argument("--limits", type=float, nargs=3)
    args = parser.parse_args()
    if args.mode == "generate" and not args.send_to_gemini:
        parser.error("Generation sends observations and labels externally. Specify --send-to-gemini to enable.")
    if args.limits and not all(0 < x < float("inf") for x in args.limits):
        parser.error("Supply finite positive velocity limits")
    rows = load_records(args.input)
    if any(row.get("split") not in ("train", "training") for row in rows):
        parser.error("Explicit training split required for synthesis")
    accepted = 0
    with Path(args.output).open("x", encoding="utf-8") as out:
        for i, row in enumerate(rows):
            if args.mode == "generate":
                row = dict(row, candidate=generate(row, args.root, args.model), teacher=args.model,
                           safety_approved=False, manual_approved=False)
            else:
                try:
                    row = verify(row, args.limits)
                except (KeyError, ValueError, TypeError) as exc:
                    print(f"Rejected row {i}: {exc}", file=sys.stderr)
                    continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            accepted += 1
    print(f"Wrote {accepted}/{len(rows)} rows")


if __name__ == "__main__":
    main()
