"""Project-wide paths and default settings.

Imported by the UI and by every script, so a single edit changes both.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
INPUT_DIR = DATA_DIR / "inputs"          # your own test images
SYNTHETIC_DIR = DATA_DIR / "synthetic"   # generated pairs (texture + structure GT)
REFERENCE_DIR = DATA_DIR / "reference"   # images taken from the lecture slides

RESULTS_DIR = ROOT / "results"
SINGLE_DIR = RESULTS_DIR / "single"
COMPARISON_DIR = RESULTS_DIR / "comparison"
OUTPUT_DIR = COMPARISON_DIR / "outputs"   # smoothed images saved by the benchmark
FIGURES_DIR = RESULTS_DIR / "figures"     # figures for the report / slides

REPORT_DIR = ROOT / "report"
SLIDES_DIR = ROOT / "slides"

# --- interactive UI ------------------------------------------------------- #
#: Longest side the UI downscales to before running an algorithm.  Relative
#: Total Variation is a global optimisation and Region Covariance is non-local,
#: so both are noticeably slower than the rolling guidance filter.
UI_MAX_SIZE = 384

#: Algorithms shown in the "compare" tab, in display order.
COMPARE_ORDER = ("rgf", "rtv", "rc")

# --- batch evaluation ----------------------------------------------------- #
DEFAULT_PRESET = "medium"

#: preset whose output images are stored in results/comparison/outputs and used
#: to build the comparison figures
REFERENCE_PRESET = "medium"

#: the Compare tab runs every method with this tuned preset and a fixed working
#: size - it is a one-click comparison, not a parameter playground
COMPARE_PRESET = REFERENCE_PRESET          # "medium": the iso-removal setting
COMPARE_MAX_SIZE = 320