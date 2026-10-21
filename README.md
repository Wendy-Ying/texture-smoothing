# ROAS 5800 Assignment 1 - Texture Smoothing

Three texture-smoothing algorithms implemented with NumPy/SciPy and exposed
through a Gradio interface:

- **RGF** - Rolling Guidance Filter
- **RTV** - Relative Total Variation
- **RC** - Region Covariance

## Quick start

```powershell
python -m pip install -r requirements.txt
python app.py
```

The UI opens at `http://127.0.0.1:7860`.

Run one image from the command line:

```powershell
python scripts\run_single.py data\reference\w3_slide056.png --algo rgf --preset medium
python scripts\run_single.py data\synthetic\mosaic.png --algo rtv --preset strong
```

Results are written to `results/single/`.

## Layout

```text
project1/
├── app.py                 Gradio UI: single algorithm, compare, about
├── smoothing/             algorithms, metrics, image I/O, filters, config
├── scripts/               CLI, benchmarks, tuning, synthetic-data generation
├── data/                  reference photos, synthetic pairs, timing images
├── results/               benchmark and tuning CSV files
└── requirements.txt
```

## Evaluation

| data | images | ground truth |
|---|---:|---|
| `data/synthetic` | 3 pairs | yes |
| `data/reference` | 7 photos | no |
| `data/inputs` | 1 illustration | no |
| `data/synthetic_large` | 3 pairs | runtime only |

With ground truth, the benchmark reports PSNR and SSIM. Without ground truth,
it reports `texture_removed` and `structure_preserved`; these should be read
together because doing nothing gives 0 and 1 respectively.

The tuned presets are `light`, `medium`, and `strong`. They are defined in
`smoothing/registry.py`; the sweep summaries are stored in `results/tuning/`.

## Reproduce

```powershell
# Full benchmark, timing sweep, and tuning summary
python scripts\rebuild_all.py

# Faster pass with the medium preset only
python scripts\rebuild_all.py --quick

# Individual stages
python scripts\run_benchmark.py --folder data\synthetic --tag synthetic --max-size 256
python scripts\tune_params.py
python scripts\analyze_tuning.py
python scripts\make_synthetic_data.py
```

Benchmark tables are written to `results/comparison/`; tuning outputs are
written to `results/tuning/`.