"""Re-run the whole evaluation pipeline in one go.

    python scripts/rebuild_all.py              # everything (about 15 min on CPU)
    python scripts/rebuild_all.py --quick      # skip the extra figures/report
    python scripts/rebuild_all.py --report     # also regenerate report/report.pdf

Steps: synthetic + reference benchmarks -> timing sweep -> comparison figures ->
RC variants -> failure cases -> (optionally) the PDF report.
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
    parser.add_argument("--quick", action="store_true", help="only the two benchmarks + figures")
    parser.add_argument("--report", action="store_true", help="also rebuild report/report.pdf")
    args = parser.parse_args()

    run([PY, "scripts/run_benchmark.py", "--folder", "data/synthetic", "--tag", "synthetic",
         "--max-size", str(args.max_size), "--no-timings"])
    run([PY, "scripts/run_benchmark.py", "--folder", "data/reference", "--tag", "reference",
         "--max-size", str(args.max_size), "--no-timings"])
    run([PY, "scripts/timing_sweep.py"])
    run([PY, "scripts/make_figures.py"])

    if not args.quick:
        run([PY, "scripts/compare_rc_variants.py"])
        run([PY, "scripts/make_failure_cases.py"])
    if args.report:
        run([PY, "scripts/make_report.py"])


if __name__ == "__main__":
    main()