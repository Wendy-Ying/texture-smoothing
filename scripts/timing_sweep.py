"""Runtime sweep used by rebuild_all.py.

Measures the three algorithms at several image sizes (the images are up-scaled
when needed, so every size is really measured) and writes
results/comparison/timings.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.params import COMPARE_ORDER, COMPARISON_DIR  # noqa: E402
from scripts.run_benchmark import write_timings  # noqa: E402

if __name__ == "__main__":
    out = write_timings(Path("data/synthetic_large"), COMPARISON_DIR,
                        [128, 192, 256, 320, 384], COMPARE_ORDER)
    print("written", out)