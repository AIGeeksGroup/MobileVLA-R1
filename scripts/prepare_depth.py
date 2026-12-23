"""Compute aligned relative depth for exactly the RGB paths in normalized annotations."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobilevla.data import load_records, normalize_path, resolve_depth_path
from mobilevla.geometry import predict_depth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--depth-root", required=True)
    args = parser.parse_args()
    seen = set()
    for source in args.input:
        for record in load_records(source):
            for frame in record["images"]:
                image = normalize_path(frame, args.image_root)
                dest = Path(resolve_depth_path(frame, args.image_root, args.depth_root, "npy"))
                if dest in seen:
                    continue
                seen.add(dest)
                with Image.open(image) as rgb:
                    depth = predict_depth(np.asarray(rgb.convert("RGB")))
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as stream:
                    np.save(stream, depth.astype(np.float32))


if __name__ == "__main__":
    main()
