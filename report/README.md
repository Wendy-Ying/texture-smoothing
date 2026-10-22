# Project 1 Report

This folder contains the two-page English report for ROAS 5800 Assignment 1.

## Build

From `D:\courses\26fall\ROAS5800\project1`:

```powershell
python report\make_report_assets.py
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error report\report.tex
```

The compiled deliverable is `report\report.pdf`.

## Contents

- `report.tex`: source for the report.
- `make_report_assets.py`: builds the qualitative comparison and the metrics table from the current result CSV files.
- `figures/ui_overview.png`: screenshot of the Gradio Single Algorithm tab.
- `figures/qualitative_comparison.png`: synthetic and real input/output comparisons.
- `generated/metrics_table.tex`: generated table consumed by `report.tex`.

The qualitative figure and table use the `medium` preset. Re-run `make_report_assets.py` after updating `results/comparison/*.csv`.

## Regenerating the UI screenshot

From the project root:

```powershell
python app.py --port 7860
```

Open `http://127.0.0.1:7860`, select the `Single Algorithm` tab, and capture the browser viewport as `figures/ui_overview.png`. Stop the Gradio process after the screenshot is saved.

## Verify

```powershell
pdfinfo report\report.pdf
pdftoppm -png -r 180 report\report.pdf page
```

The report must remain at two A4 pages or fewer.
