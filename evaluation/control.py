"""Evaluate a QUARD environment adapter or run the onboard Go2 client."""
import argparse
from functools import partial
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobilevla.control import evaluate_quard, go2_client, remote_prediction, run_go2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("quard", "go2"))
    parser.add_argument("--factory", required=True, help="module:function creating the environment or onboard source")
    parser.add_argument("--url", required=True)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--limits", nargs=3, type=float, metavar=("VX", "VY", "YAW"))
    parser.add_argument("--max-age", type=float)
    parser.add_argument("--interface")
    parser.add_argument("--execute", action="store_true", help="Enable motion on the specified Go2 interface")
    args = parser.parse_args()
    if args.execute and (args.mode != "go2" or not args.interface):
        parser.error("--execute requires go2 and --interface")
    if args.mode == "go2" and (not args.limits or not args.max_age or args.max_age <= 0):
        parser.error("Go2 requires --limits VX VY YAW and --max-age in seconds")
    module, name = args.factory.split(":")
    source = getattr(importlib.import_module(module), name)()
    try:
        if args.mode == "quard":
            results = evaluate_quard(source, partial(remote_prediction, args.url), args.episodes, args.horizon)
            print(json.dumps(results, indent=2))
        else:
            predict = partial(remote_prediction, args.url, timeout=args.max_age)
            client = go2_client(args.interface, args.max_age) if args.execute else None
            commands = run_go2(source, predict, client, limits=args.limits, max_age=args.max_age, steps=args.horizon)
            print(json.dumps([vars(c) for c in commands]))
    finally:
        source.close()


if __name__ == "__main__":
    main()
