"""Turn the raw sweeps of ``tune_params.py`` into preset choices.

Reads  results/tuning/trials_<algo>.csv
Writes results/tuning/summary.csv

Selection rule (iso-removal)
----------------------------
For a target amount of removed texture, keep the configurations that are within
``tolerance`` of the target and pick the one that preserves the structure best.
This makes the three algorithms comparable: "who keeps the outline best when
everyone removes the same amount of texture".

Usage::

    python scripts/analyze_tuning.py
    python scripts/analyze_tuning.py --targets 0.40 0.55 0.70
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smoothing.config import RESULTS_DIR  # noqa: E402

TUNING_DIR = RESULTS_DIR / "tuning"
LEVELS = ("light", "medium", "strong")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for key in ("texture_removed", "structure_preserved", "structure_std", "seconds"):
            r[key] = float(r[key])
    return rows


def pick(rows: list[dict], target: float, tolerance: float) -> dict | None:
    """Closest config to the target removal; structure only breaks near-ties.

    Matching the removal first is what makes the comparison "iso-removal"; using
    structure as the primary key would silently drift to weaker settings.
    """
    pool = [r for r in rows if abs(r["texture_removed"] - target) <= tolerance]
    if not pool:
        pool = sorted(rows, key=lambda r: abs(r["texture_removed"] - target))[:3]
    best_diff = min(abs(r["texture_removed"] - target) for r in pool)
    close = [r for r in pool if abs(r["texture_removed"] - target) <= best_diff + 0.01]
    return max(close, key=lambda r: r["structure_preserved"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs=3, type=float, default=[0.40, 0.55, 0.70])
    parser.add_argument("--tolerance", type=float, default=0.045)
    parser.add_argument("--out", type=Path, default=TUNING_DIR)
    args = parser.parse_args()

    summary = []
    for algo in ("rgf", "rtv", "rc"):
        path = args.out / f"trials_{algo}.csv"
        if not path.exists():
            print(f"missing {path}, skipped")
            continue
        rows = read_rows(path)
        picks = {lvl: pick(rows, tgt, args.tolerance)
                 for lvl, tgt in zip(LEVELS, args.targets)}
        print(f"\n=== {algo.upper()} ===")
        for lvl, r in picks.items():
            if r is None:
                print(f"  {lvl:>6s}: no configuration close to the target")
                continue
            print(f"  {lvl:>6s}: {r['params']:<58s} tex={r['texture_removed']:.3f} "
                  f"struct={r['structure_preserved']:.3f}")
            summary.append(dict(dataset="reference", algorithm=algo, level=lvl,
                                params=r["params"], target=dict(zip(LEVELS, args.targets))[lvl],
                                texture_removed=r["texture_removed"],
                                structure_preserved=r["structure_preserved"],
                                seconds=r["seconds"]))

    if summary:
        out = args.out / "summary.csv"
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        print("\nwritten", out)


if __name__ == "__main__":
    main()