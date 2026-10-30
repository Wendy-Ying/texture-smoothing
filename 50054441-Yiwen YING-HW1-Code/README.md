# ROAS 5800 Assignment 1 — Texture Smoothing UI

This submission provides a Gradio user interface for comparing three texture-smoothing algorithms:

- Rolling Guidance Filter (RGF)
- Relative Total Variation (RTV)
- Region Covariance Filter (RC)

The interface supports running one algorithm with adjustable parameters or comparing all three algorithms on the same image.

## Requirements

- Python 3.10 or later
- NumPy
- SciPy
- Pillow
- Gradio

Install the required packages from this directory:

```bash
python -m pip install -r requirements.txt
```

## Run the UI

```bash
python app.py
```

Then open the following address in a web browser:

```text
http://127.0.0.1:7860
```

Optional command-line arguments:

```bash
python app.py --port 7860 --host 127.0.0.1
python app.py --share
python app.py --max-size 384
```

## Example Images

The UI automatically loads example images from:

```text
data/inputs/
```

Supported formats are PNG, JPG, JPEG, BMP, WebP, TIFF, and TIF. Add or remove images in this folder and restart the application to refresh the example gallery. Users may also upload their own images directly through the UI.

## Project Structure

```text
Code/
├── app.py                         Gradio UI and event handlers
├── requirements.txt               Python dependencies
├── README.md                      Setup and usage instructions
├── data/
│   └── inputs/                    Automatically loaded example images
└── smoothing/
    ├── __init__.py
    ├── registry.py                Algorithm registration and parameter presets
    ├── rolling_guidance.py        Rolling Guidance Filter
    ├── rtv.py                     Relative Total Variation
    ├── region_covariance.py       Region Covariance Filter
    ├── filtering.py               Shared filtering operations
    ├── optim.py                   Sparse optimization utilities
    ├── image_io.py                Image conversion and resizing
    ├── metrics.py                 Evaluation metrics
    ├── visualize.py               Result visualization
    └── config.py                  Paths and shared settings
```

## Interface

- **Single algorithm:** select RGF, RTV, or RC; choose a preset or adjust parameters; inspect the smoothed image, removed texture layer, runtime, and quality measurements.
- **Compare:** run all three algorithms on one input image and view their results side by side.

All algorithms operate locally. No image is uploaded to an external service unless Gradio's optional `--share` mode is used.
