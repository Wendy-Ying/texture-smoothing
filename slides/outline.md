# Slide outline (PowerPoint) - 14 slides

**Status: not built yet.** Everything needed exists: 17 figures in
`results/figures/`, 4 UI screenshots in `results/ui/`, and the numbers in
`results/comparison/*.csv`. The assignment requires: background, motivation,
algorithm details, comparison results, and the drawbacks.

| # | slide | material |
|---|---|---|
| 1 | Title - name / student ID / course; UI screenshot | `results/ui/ui_01_single_algorithm.png` |
| 2 | Problem background - texture vs structure | W3 slides 2-4; `comparison_test.png` (input panel) |
| 3 | Motivation - texture as a nuisance variable for robots / AD; downstream tasks suffer | lecture W3 p.2-7 |
| 4 | Problem definition - what is removed / preserved; applications | W3 slide 6 |
| 5 | The three methods at a glance - one line + one image each | `comparison_w3_slide056.png` |
| 6 | Rolling Guidance Filter - step 1 Gaussian, step 2 rolling joint bilateral | W3 p.130-138 |
| 7 | Relative Total Variation - D vs K, the energy, the IRLS system | W3 p.25-29 |
| 8 | Region Covariance - 7-D features, region covariance, model 1 vs model 2 | `rc_variants.png` |
| 9 | Implementation + UI - architecture, one-click compare, tuned presets | `results/ui/ui_02_compare.png` |
| 10 | Experimental setup - synthetic + lecture + own image, metrics, iso-removal tuning | `results/tuning/tuning_rgf.png` |
| 11 | Parameter tuning - Pareto frontier, the three selected presets, why iso-removal matters | `results/tuning/tuning_{rgf,rtv,rc}.png` |
| 12 | Comparison results - 6-panel grid on the cross-stitch photo and on the own image | `comparison_w3_slide056.png`, `comparison_test.png` |
| 13 | Quantitative results - Table 1/2 numbers + runtime curve | `runtime.png`, `no_reference.png` |
| 14 | Drawbacks + conclusion - one failing case per method | `failure_cases.png` |

## Notes for building the deck

* `results/figures/*.png` are print-ready (170 dpi, labelled panels).
* The UI screenshots are the evidence for the "UI" requirement.
* Keep the drawbacks slide honest: `failure_cases.png` already shows RGF at the
  wrong scale, RTV over-smoothing, RC blurring the boundary, and the bilateral
  baseline doing nothing.
* If a slide needs a number, take it from `results/comparison/*.csv`, not from
  memory (the presets were re-tuned, so older numbers are stale).