# ROAS 5800 - Assignment 1: Texture Smoothing

Three low-level-vision algorithms that remove **small-scale texture** while keeping
**large-scale structure**, implemented from scratch in NumPy/SciPy and wrapped in a
Gradio interface.

| document | contents |
|---|---|
| `README.md` | this file - overview, experiments, results |
| `README.zh-CN.md` | the same in Chinese |
| `CODE_GUIDE.md` | file-by-file walkthrough of the code (Chinese) |
| `report/report.pdf` | the 2-page report |

| algorithm | reference | idea | main drawback |
|---|---|---|---|
| **RGF** | Zhang et al., ECCV 2014 | Gaussian kills small structures, then a joint bilateral filter rolls with the previous output as guidance | single scale: `sigma_s` must match the texture size |
| **RTV** | Xu et al., SIGGRAPH Asia 2012 | penalise the ratio of window total variation to window inherent variation; solve by IRLS | strong settings erase structure |
| **Region Covariance** | Karacan et al., SIGGRAPH Asia 2013 | 7-D feature patch -> region covariance -> non-local weighted average | softens object boundaries; steep response to sigma |

---

## 1. Quick start

```powershell
cd D:\courses\26fall\ROAS5800\project1

# UI (http://127.0.0.1:7860); add --force-light to pin the light palette
.venv\Scripts\python.exe app.py

# one image, one algorithm
.venv\Scripts\python.exe scripts\run_single.py data\reference\w3_slide056.png --algo rtv --preset medium

# tests
.venv\Scripts\python.exe tests\test_smoke.py
```

## 2. Layout

```
project1/
├── app.py                  Gradio UI (single / compare / about)
├── algorithms/             registry + RGF + RTV + Region Covariance
├── core/                   image_io, filtering, optim, metrics, visualize
├── configs/params.py       paths and constants
├── scripts/                data generation, benchmarks, tuning, figures, report
├── data/                   synthetic (3 pairs with GT) / reference (7 lecture photos)
│                           / inputs (author's own image) / synthetic_large (timing)
├── results/                comparison CSVs + outputs, 17 figures, tuning, 4 UI shots
├── report/                 report.pdf, report_fig1.png, outline.md
└── slides/outline.md
```

## 3. Evaluation

* **Synthetic pairs** (3, 256 px) with a structure-only ground truth -> PSNR / SSIM.
* **Lecture photographs** (7) and one hand-drawn illustration (1) without ground
  truth -> two no-reference measures that must be read together:
  `texture_removed` (high-pass energy removed) and `structure_preserved`
  (gradient ratio on the strongest large-scale edges).

**Parameter tuning (iso-removal).** The original "medium" presets removed 0.52,
0.64 and 0.83 of the texture, so comparing structure preservation was unfair.
52 configurations were swept on five images; for the removal targets
0.40 / 0.55 / 0.75 the configuration with the best structure preservation was
kept:

| method | light | medium | strong |
|---|---|---|---|
| RGF | `sigma_s=3, sigma_r=0.05` | `sigma_s=3, sigma_r=0.10` | `sigma_s=4, sigma_r=0.20` |
| RTV | `lam=3e-4, sigma=3` | `lam=8e-4, sigma=2` | `lam=2e-3, sigma=3` |
| RC  | `k=9, r=8, sigma=0.05` | `k=11, r=8, sigma=0.05` | `k=7, r=8, sigma=0.15` |

## 4. Results (medium preset, means)

**Lecture photographs (7 images, no GT)**

| method | texture removed | structure preserved | time (s) |
|---|---|---|---|
| RGF | 0.521 | **0.993** | 3.51 |
| RTV | **0.541** | 0.924 | 2.45 |
| RC  | 0.459 | 0.955 | **1.72** |

**Synthetic pairs (3 images, GT)**

| method | PSNR (dB) | SSIM |
|---|---|---|
| **RGF** | **23.26** | 0.806 |
| RTV | 22.29 | **0.846** |
| RC  | 20.86 | 0.601 |

**Author's illustration**: RGF 0.545 / 0.999, RTV 0.517 / 0.985, RC 0.261 / 0.997
(`results/figures/comparison_test.png`).

What the numbers say:

1. At a comparable amount of removed texture, **RGF preserves the outline best**
   (0.993), RC is next (0.955), RTV is last (0.924).
2. At *strong* strength the gap widens: RTV falls to 0.71 while RGF and RC stay
   at 0.83-0.84.
3. The ranking **reverses on the synthetic pairs** (RTV has the highest SSIM):
   their structure is purely low-frequency, so a stronger smoother is rewarded.
   Reporting both datasets makes this dependence explicit.
4. Runtime order on this CPU is RC < RTV < RGF; absolute seconds depend on load.

## 5. UI

* **Single algorithm** - upload/example, algorithm + preset, parameter sliders,
  then `smoothed`, `removed texture` and the two measures.
* **Compare** - one click runs all three methods with their tuned preset; no
  parameter controls, just the figure and the table.
* **About** - references and parameter ranges.

The interface is English-only and the four screenshots are in `results/ui/`.

## 6. Implementation notes

* RTV assembles a sparse 5-point Laplacian and factorises it once per IRLS step
  for all three colour channels.
* Region Covariance computes the region statistics with box filters (O(1) per
  pixel) and takes each neighbourhood offset as a padded slice instead of an
  image copy (384 px: ~12 s -> ~3 s, identical output).
* `backend="kdtree"` is available as an alternative global 64-NN search; it only
  wins for the exact `stride=1` search, so the default stays `window`.

## 7. Known limitations

* RGF is single-scale (see `results/figures/failure_cases.png`, left panel).
* RTV over-smooths at strong settings (middle panel).
* Region Covariance blurs the object boundary (right panel).
* The no-reference measures are proxies and reward sharpening; the visual grids
  are part of the evidence.
* RTV's `lam` is implementation dependent (re-calibrated to 1e-4..3e-3).
* The two RC similarity models live on different distance scales (~500x), so
  `sigma` is not transferable between them.

## 8. Rebuild everything

```powershell
.venv\Scripts\python.exe scripts\rebuild_all.py --report   # full pipeline + PDF
.venv\Scripts\python.exe scripts\rebuild_all.py --quick    # benchmarks + figures only
```

See `CODE_GUIDE.md` §8 for the individual scripts.