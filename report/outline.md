# Report: what is in `report/report.pdf`

**Status: written.** The outline below was used to build the actual 2-page PDF
(verified with `pypdf`: 2 pages, A4) by `scripts/make_report.py`. The numbers in
the tables are read directly from `results/comparison/metrics_*.csv`, so re-running
the benchmarks + `make_report.py` keeps the report in sync.

Before submitting, edit the two constants at the top of `scripts/make_report.py`:
`NAME` and `STUDENT_ID`.

Title: **Texture Smoothing: Rolling Guidance vs. Relative Total Variation vs. Region Covariance**

## Page 1

| section | content |
|---|---|
| 1. Introduction | texture as a nuisance variable for robots/AD; the three contributions |
| 2. Methods | 2.1 RGF (two steps, joint bilateral with the previous output as guidance); 2.2 RTV (energy, D/K ratio, IRLS, sparse system); 2.3 RC (7-D features, region covariance, two similarity models); 2.4 implementation notes |
| 3. Experimental Setup | data (3 synthetic pairs + 7 lecture photos + the author's illustration), metrics (PSNR/SSIM vs the no-reference pair), the iso-removal tuning (52 configs, targets 0.40/0.55/0.75) |
| 4. Results | **Table 1** - real photographs, medium preset: texture removed / structure preserved / time for the 3 methods + 2 baselines |

## Page 2

| section | content |
|---|---|
| 4. Results (cont.) | **Table 2** - synthetic pairs: PSNR / SSIM; **Figure 1** - six panels (input, RGF, RTV, RC, Gaussian, bilateral) on a cross-stitch photo |
| 5. Discussion and Limitations | iso-removal ranking; why the synthetic ranking differs (Gaussian wins on SSIM because the GT is low-frequency); five limitations |
| 6. Conclusion | RGF is the safest default; RTV over-smooths at strong strength; RC is no longer the slowest after the vectorised implementation |
| References | Xu 2012, Karacan 2013, Zhang 2014, Tomasi & Manduchi 1998 |

## Materials used

* Tables: `results/comparison/metrics_reference.csv`, `metrics_synthetic.csv`
* Figure 1: `report/report_fig1.png` (built from `data/reference/w3_slide056.png`
  and `results/comparison/outputs/w3_slide056_*.png`)

## Regenerate

```powershell
.venv\Scripts\python.exe scripts\make_report.py
# or, with fresh experiments:
.venv\Scripts\python.exe scripts\rebuild_all.py --report
```