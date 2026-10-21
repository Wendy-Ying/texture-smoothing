"""Run one algorithm on one image from the command line.

Examples
--------
    python scripts/run_single.py data/synthetic/mosaic.png --algo rtv --preset strong
    python scripts/run_single.py my_photo.jpg --algo rc --set patch_size=11 --set sigma=0.25
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smoothing import ALGORITHMS, PRESET_NAMES, get_algorithm  # noqa: E402
from smoothing.config import SINGLE_DIR  # noqa: E402
from smoothing.image_io import load_image, resize_max_side, save_image  # noqa: E402
from smoothing.metrics import edge_preservation, residual_energy  # noqa: E402
from smoothing.visualize import contact_sheet, detail_layer  # noqa: E402


def _cast(algo, key: str, raw: str):
    for p in algo.params:
        if p.key == key:
            if p.is_choice:
                return raw
            return int(float(raw)) if p.integer else float(raw)
    raise KeyError(f"{algo.key} has no parameter {key!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="run one texture-smoothing algorithm")
    parser.add_argument("image", type=Path)
    parser.add_argument("--algo", default="rgf", choices=sorted(ALGORITHMS))
    parser.add_argument("--preset", default="medium", choices=list(PRESET_NAMES))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a parameter, can be repeated")
    parser.add_argument("--max-size", type=int, default=0, help="0 = keep the original size")
    parser.add_argument("--out", type=Path, default=SINGLE_DIR)
    args = parser.parse_args()

    algo = get_algorithm(args.algo)
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key.strip()] = _cast(algo, key.strip(), value.strip())
    params = algo.resolve(args.preset, **overrides)

    img = load_image(args.image)
    if args.max_size:
        img = resize_max_side(img, args.max_size)

    t0 = time.perf_counter()
    out = algo.run(img, **params)
    secs = time.perf_counter() - t0

    stem = f"{args.image.stem}_{algo.key}_{args.preset}"
    save_image(args.out / f"{stem}.png", out)
    save_image(args.out / f"{stem}_detail.png", detail_layer(img, out))
    contact_sheet([("input", img), (f"{algo.name}  {secs:.2f}s", out),
                   ("removed texture", detail_layer(img, out))], cols=3).save(
        args.out / f"{stem}_sheet.png")

    print(f"algorithm      : {algo.name}")
    print(f"parameters     : {params}")
    print(f"size           : {img.shape[1]}x{img.shape[0]}")
    print(f"time           : {secs:.3f} s")
    print(f"removed energy : {residual_energy(img, out):.4f}")
    print(f"edge preserve  : {edge_preservation(img, out):.4f}")
    print(f"written to     : {args.out}")


if __name__ == "__main__":
    main()