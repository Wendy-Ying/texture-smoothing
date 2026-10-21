"""Re-run the evaluation pipeline in one go.

    python scripts/rebuild_all.py              # all benchmarks + tuning summary
    python scripts/rebuild_all.py --quick      # medium preset only, no tuning summary

Steps: synthetic benchmark + timing sweep -> reference benchmark -> tuning summary.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(args: list[str]) -> None:
    print(f"\n$ {' '.join(args)}")
    t0 = time.perf_counter()
    subprocess.run(args, cwd=ROOT, check=True)
    print(f"  done in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-size", type=int, default=256)
    parser.add_argument("--quick", action="store_true",
                        help="run only the medium preset and skip tuning")
    args = parser.parse_args()

    quick = ["--quick"] if args.quick else []
    run([PY, "scripts/run_benchmark.py", "--folder", "data/synthetic",
         "--tag", "synthetic", "--max-size", str(args.max_size), *quick])
    run([PY, "scripts/run_benchmark.py", "--folder", "data/reference",
         "--tag", "reference", "--max-size", str(args.max_size),
         "--no-timings", *quick])
    if not args.quick:
        run([PY, "scripts/analyze_tuning.py"])


if __name__ == "__main__":
    main()
