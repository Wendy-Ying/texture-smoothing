"""Project paths and shared defaults."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
INPUT_DIR = DATA_DIR / "inputs"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
REFERENCE_DIR = DATA_DIR / "reference"

RESULTS_DIR = ROOT / "results"
SINGLE_DIR = RESULTS_DIR / "single"
COMPARISON_DIR = RESULTS_DIR / "comparison"

# Interactive UI
UI_MAX_SIZE = 384
COMPARE_ORDER = ("rgf", "rtv", "rc")
COMPARE_PRESET = "medium"
COMPARE_MAX_SIZE = 320

# Batch evaluation
DEFAULT_PRESET = "medium"