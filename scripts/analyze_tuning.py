"""Turn the raw sweeps of ``tune_params.py`` into preset choices.

Reads  results/tuning/trials_<algo>.csv
Writes results/tuning/summary.csv, results/tuning/tuning_<algo>.png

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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.params import RESULTS_DIR  # noqa: E402

TUNING_DIR = RESULTS_DIR / "tuning"
LEVELS = ("light", "medium", "strong")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for key in ("texture_removed", "structure_preserved", "structure_std", "seconds"):
            r[key] = float(r[key])
    return rows


def pareto(rows: list[dict]) -> list[dict]:
    """Configurations that are not dominated (more removal AND better structure)."""
    frontier, best = [], -1.0
    for r in sorted(rows, key=lambda d: d["texture_removed"]):
        if r["structure_preserved"] > best:
            best = r["structure_preserved"]
            frontier.append(r)
    return frontier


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


def plot(algo: str, rows: list[dict], picks: dict[str, dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tex = np.array([r["texture_removed"] for r in rows])
    struct = np.array([r["structure_preserved"] for r in rows])
    secs = np.array([r["seconds"] for r in rows])
    front = pareto(rows)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    sc = ax.scatter(tex, struct, c=secs, cmap="viridis", s=42,
                    edgecolor="white", linewidth=0.5, zorder=2)
    ax.plot([r["texture_removed"] for r in front],
            [r["structure_preserved"] for r in front],
            "--", color="#888888", lw=1.0, zorder=1, label="Pareto frontier")

    colors = {"light": "#3b82f6", "medium": "#f59e0b", "strong": "#ef4444"}
    for level, r in picks.items():
        if not r:
            continue
        ax.scatter([r["texture_removed"]], [r["structure_preserved"]], s=150,
                   facecolor="white", edgecolor=colors[level], linewidth=2.2,
                   zorder=4, label=f"{level}: {r['params']}")
        ax.annotate(level, (r["texture_removed"], r["structure_preserved"]),
                    xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=8, color=colors[level], weight="bold")

    ax.set_xlabel("texture removed  (higher = more texture gone)")
    ax.set_ylabel("structure preserved  (higher = outline kept)")
    ax.set_title(f"{algo.upper()} parameter sweep ({len(rows)} configurations)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.2, loc="lower left", framealpha=0.9)
    fig.colorbar(sc, label="runtime (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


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
        plot(algo, rows, picks, args.out / f"tuning_{algo}.png")
        print(f"  -> {args.out / f'tuning_{algo}.png'}")

    if summary:
        out = args.out / "summary.csv"
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        print("\nwritten", out)


if __name__ == "__main__":
    main()