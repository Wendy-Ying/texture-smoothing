"""Gradio UI for the three texture-smoothing algorithms (Assignment 1).

Run with::

    .venv\\Scripts\\python.exe app.py                (Windows)
    python app.py --port 7860 --share               (any platform)

Tabs
----
1. Single algorithm : upload an image, pick an algorithm + parameters, inspect
   the smoothed image, the removed texture layer, the runtime and two
   no-reference quality measures.
2. Compare          : run the three algorithms on the same image (tuned preset)
   and produce a side-by-side figure + table.
3. About            : references and short descriptions of every method.
"""

from __future__ import annotations

import argparse
import time

import gradio as gr
import numpy as np

from algorithms import ALGORITHMS, PRESET_NAMES, get_algorithm
from configs.params import ROOT  # noqa: E402
from configs.params import (  # noqa: E402
    COMPARE_MAX_SIZE, COMPARE_ORDER, COMPARE_PRESET, DEFAULT_PRESET,
    REFERENCE_DIR, SYNTHETIC_DIR, UI_MAX_SIZE,
)
from core.image_io import ensure_float01, resize_max_side
from core.metrics import (
    edge_preservation, residual_energy, structure_preservation, texture_removal,
)
from core.visualize import contact_sheet, detail_layer

#: flattened (algorithm, parameter) order used by the Gradio event signature
PARAM_ORDER = [(k, p.key) for k, algo in ALGORITHMS.items() for p in algo.params]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _split_params(algo_key: str, values: list) -> dict:
    """Pick the parameter values that belong to ``algo_key``."""
    out, i = {}, 0
    for key, algo in ALGORITHMS.items():
        for p in algo.params:
            if key == algo_key:
                out[p.key] = values[i]
            i += 1
    return out


def _prepare(image: np.ndarray, max_size: int) -> np.ndarray:
    if image is None:
        raise gr.Error("Please upload an image first.")
    return np.ascontiguousarray(resize_max_side(image, int(max_size)))


def _run(algo_key: str, img: np.ndarray, **params):
    algo = get_algorithm(algo_key)
    t0 = time.perf_counter()
    out = algo.run(img, **params)
    return out, time.perf_counter() - t0


def _measure(img_in: np.ndarray, img_out: np.ndarray) -> str:
    """No-reference measures (a photo has no ground truth to compare against)."""
    return (
        f"texture removed **{texture_removal(img_in, img_out):.3f}** &middot; "
        f"structure kept **{structure_preservation(img_in, img_out):.3f}** &middot; "
        f"removed energy {residual_energy(img_in, img_out):.3f} &middot; "
        f"edge ratio {edge_preservation(img_in, img_out):.3f}"
    )


def _example_images(limit: int = 4) -> list[str]:
    """Bundled images offered as ``gr.Examples`` thumbnails (they ship with the code)."""
    picks = [
        REFERENCE_DIR / "w3_slide056.png",   # cross-stitch teddy (real photo)
        REFERENCE_DIR / "w3_slide068.png",   # pixel-art santa
        SYNTHETIC_DIR / "mosaic.png",        # synthetic, has a ground truth
        SYNTHETIC_DIR / "noise.png",
    ]
    return [str(p) for p in picks[:limit] if p.exists()]


# --------------------------------------------------------------------------- #
# tab 1: single algorithm
# --------------------------------------------------------------------------- #
def run_single(image, algo_key, preset, max_size, *param_values):
    img = _prepare(image, max_size)
    params = _split_params(algo_key, list(param_values))
    out, secs = _run(algo_key, img, **params)

    algo = get_algorithm(algo_key)
    shown = ", ".join(f"{k}={v}" for k, v in params.items())
    info = (
        f"**{algo.name}** &middot; {secs:.2f} s &middot; "
        f"{img.shape[1]}&times;{img.shape[0]} px &middot; `{shown}`  \n"
        + _measure(img, out) + "  \n"
        f"<sub>{algo.reference}</sub>"
    )
    return out, detail_layer(img, out), info


# --------------------------------------------------------------------------- #
# tab 2: compare
# --------------------------------------------------------------------------- #
def run_compare(image):
    """Run every method with its tuned preset (no user parameters)."""
    img = _prepare(image, COMPARE_MAX_SIZE)
    items = [("input", img)]
    rows = [f"*every method runs with its tuned **{COMPARE_PRESET}** preset "
            f"({COMPARE_MAX_SIZE} px, equal amount of texture removed)*", "",
            "| method | params | time (s) | texture removed | structure kept |",
            "|---|---|---|---|---|"]

    for key in COMPARE_ORDER:
        algo = get_algorithm(key)
        params = algo.resolve(COMPARE_PRESET)
        out, secs = _run(key, img, **params)
        items.append((f"{algo.key}: {secs:.1f}s", out))
        params_txt = ", ".join(f"{k}={v}" for k, v in params.items())
        rows.append(
            f"| {algo.name} | `{params_txt}` | {secs:.2f} | "
            f"{texture_removal(img, out):.3f} | {structure_preservation(img, out):.3f} |"
        )

    # input + three methods -> a balanced 2x2 grid
    cols = 2 if len(items) == 4 else 3
    sheet = contact_sheet(items, cols=cols)
    return np.asarray(sheet), "\n".join(rows)


# --------------------------------------------------------------------------- #
# tab 3: about
# --------------------------------------------------------------------------- #
def about_md() -> str:
    lines = ["## Methods", ""]
    for algo in ALGORITHMS.values():
        lines += [f"### {algo.name}", algo.description, "",
                  f"*Reference*: {algo.reference}", ""]
        lines += ["| parameter | default | range |", "|---|---|---|"]
        for p in algo.params:
            rng = ", ".join(p.choices) if p.is_choice else f"{p.minimum} - {p.maximum}"
            lines.append(f"| `{p.key}` | {p.default} | {rng} |")
        lines.append("")
    lines += ["## Practical notes", "",
              "* Texture smoothing has no ground-truth image for natural photos, so the two",
              "  no-reference measures are reported: **texture removed** (high-pass energy) and",
              "  **structure preserved** (large-scale edge preservation). They must be read",
              "  together - a filter that changes nothing scores 0.0 / 1.0.",
              "  On the synthetic pairs in `data/synthetic` a real PSNR/SSIM against the",
              "  structure-only ground truth is computed by `scripts/run_benchmark.py`.",
              "* Region Covariance and Relative Total Variation are the slow ones; the UI",
              "  downscales the upload to keep the interaction responsive."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
#: ``gr.Image`` exposes a ``placeholder`` (used below for the upload hint), but
#: the wrapper of the empty image still carries a localised ``title`` tooltip.
#: This snippet rewrites any CJK ``title`` / ``aria-label`` in the page using the
#: mapping below (unknown ones are dropped rather than shown in Chinese).
EN_TOOLTIPS_JS = r"""
(() => {
  // Gradio localises its own chrome (tooltips, toast titles) from the browser
  // locale; these strings are the only non-English text this app can show.
  const map = {
    "\u5c06\u56fe\u50cf\u6587\u4ef6\u62d6\u653e\u5230\u6b64\u5904\u4ee5\u4e0a\u4f20":
      "Drop an image file here to upload",
    "\u5c06\u56fe\u50cf\u62d6\u653e\u5230\u6b64\u5904": "Drop Image Here",
    "\u70b9\u51fb\u4e0a\u4f20": "Click to Upload",
    "\u9519\u8bef": "Error",
    "\u8bbe\u7f6e": "Settings",
    "\u6e05\u9664": "Clear",
    "\u4e0b\u8f7d": "Download",
    "\u79fb\u9664": "Remove",
    "\u79fb\u9664\u56fe\u50cf": "Remove image",
    "\u6b63\u5728\u4e0a\u4f20...": "Uploading...",
    "\u901a\u8fc7 API \u4f7f\u7528": "Use via API"
  };
  const cjk = /[\u3400-\u9fff]/;

  const fixAttributes = () => {
    document.querySelectorAll("[title], [aria-label]").forEach((el) => {
      ["title", "aria-label"].forEach((attr) => {
        const value = el.getAttribute(attr);
        if (value && cjk.test(value)) {
          const english = map[value];
          if (english) el.setAttribute(attr, english);
          else el.removeAttribute(attr);
        }
      });
    });
  };

  const fixText = () => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      const value = node.nodeValue;
      if (!value || !cjk.test(value)) continue;
      const trimmed = value.trim();
      const english = map[trimmed];
      if (english) node.nodeValue = value.replace(trimmed, english);
    }
  };

  const fix = () => { fixAttributes(); fixText(); };
  fix();
  new MutationObserver(fix).observe(document.documentElement, {
    childList: true, subtree: true, characterData: true,
    attributes: true, attributeFilter: ["title", "aria-label"],
  });
})();
"""


def gradio_major() -> int:
    try:
        return int(str(gr.__version__).split(".")[0])
    except Exception:  # pragma: no cover
        return 5


def ui_css(force_light: bool = False) -> str:
    """Page CSS.

    * drops the Gradio footer / API / settings chrome - screenshots of this UI go
      into the report and the slides;
    * with ``force_light`` the light palette is pinned even when the browser asks
      for dark mode (see ``scripts/make_light_override.py``), so the screenshots
      stay readable on paper.
    """
    css = """
    /* keep the Gradio footer / API / settings chrome out of the way */
    footer { display: none !important; }
    .show-api, .settings, .record, .built-with { display: none !important; }

    /* use the whole window instead of Gradio's narrow default container */
    .gradio-container { max-width: 100% !important; padding-bottom: 30px !important; }
    .page-header { margin-bottom: 2px !important; }
    .page-header h1 { margin: 0 0 2px 0 !important; font-size: 1.45rem !important; }

    /* radio options on one line (they are short: 3 algorithms, 3 presets),
       with a little breathing room: the pill must be clearly larger than its
       text, and the options must not touch the fieldset border */
    .row-options { padding: 2px 10px 8px 10px !important; }
    .row-options .wrap { display: flex !important; flex-direction: row !important;
                         flex-wrap: wrap !important; gap: 6px 12px !important; }
    .row-options label { margin: 0 !important; padding: 5px 11px !important;
                         flex: 0 1 auto !important; font-size: 0.9rem !important;
                         border-radius: var(--radius-md) !important; }

    /* parameters flow into a responsive grid instead of one tall column
       (Gradio wraps the children of a Group in an inner .form element) */
    .param-grid { padding: 0 !important; border: none !important; background: none !important; }
    /* Gradio nests .param-grid > .styler > .form > slider blocks, so the grid
       goes on the .form element - that is the one holding the sliders */
    .param-grid .form {
        display: grid !important;
        grid-template-columns: repeat(auto-fit, minmax(126px, 1fr)) !important;
        gap: 0 12px !important; align-items: start; }
    .param-grid .form > * { min-width: 0 !important; }
    /* a two-option radio needs two cells, otherwise its options wrap */
    .param-grid .form > .wide-param { grid-column: span 2 !important; }

    /* example thumbnails: a compact strip instead of a 2x2 block */
    button.gallery-item { width: 54px !important; height: 54px !important;
                          min-width: 54px !important; min-height: 54px !important;
                          max-width: 54px !important; max-height: 54px !important; }
    button.gallery-item img { width: 100% !important; height: 100% !important;
                              object-fit: cover; }

    /* row 2: one rectangle that holds every algorithm-related control */
    .algo-panel { background: var(--background-fill-secondary) !important;
                  border: 1px solid var(--border-color-primary) !important;
                  border-radius: var(--radius-lg) !important;
                  padding: 6px 10px 10px 10px !important; }
    .algo-panel > .styler, .algo-panel .form { background: none !important; }

    /* tighter blocks overall */
    .block { padding: 4px !important; }
    .block > .label-wrap { padding: 0 2px !important; }
    .metric-line { font-size: 0.85rem !important; line-height: 1.4 !important; }
    .metric-line p { margin: 0 !important; }
    """
    if force_light:
        override = ROOT / "assets" / "force_light.css"
        if override.exists():
            css += "\n" + override.read_text(encoding="utf-8")
        else:
            print(f"[warn] {override} not found - run scripts/make_light_override.py")
    return css


def build_ui(default_max_size: int = UI_MAX_SIZE) -> gr.Blocks:
    """Build the Blocks graph.  CSS / theme are attached in :func:`main` on
    Gradio >= 6 (they moved from ``Blocks`` to ``launch``)."""
    algo_choices = [(a.name, a.key) for a in ALGORITHMS.values()]
    blocks_kwargs = {"title": "ROAS 5800 - Texture Smoothing"}
    if gradio_major() < 6:
        blocks_kwargs["theme"] = gr.themes.Soft()
        blocks_kwargs["css"] = ui_css(force_light=False)

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# Texture smoothing &middot; ROAS 5800 Assignment 1\n"
            "<sub>Rolling Guidance Filter &middot; Relative Total Variation &middot; "
            "Region Covariance &mdash; remove small-scale texture, keep structure</sub>",
            elem_classes=["page-header"],
        )

        with gr.Tab("Single algorithm"):
            # ---- row 1: input + examples | smoothed | removed texture --------
            with gr.Row(equal_height=False):
                with gr.Column(scale=2, min_width=250):
                    img_in = gr.Image(label="input", type="numpy", height=160,
                                      placeholder="Drop an image here, or click to upload")
                    examples = _example_images()
                    if examples:
                        gr.Examples(examples=examples, inputs=img_in, label="examples")
                with gr.Column(scale=3, min_width=250):
                    img_out = gr.Image(label="smoothed (structure)", height=260)
                with gr.Column(scale=3, min_width=250):
                    img_res = gr.Image(label="removed texture layer", height=260)

            # ---- row 2: one panel holding everything about the algorithm -----
            with gr.Group(elem_classes=["algo-panel"]):
                with gr.Row(equal_height=False):
                    algo_radio = gr.Radio(choices=algo_choices, value=algo_choices[0][1],
                                          label="algorithm", scale=4,
                                          elem_classes=["row-options"])
                    preset_radio = gr.Radio(choices=list(PRESET_NAMES), value=DEFAULT_PRESET,
                                            label="strength preset", scale=4,
                                            elem_classes=["row-options"])
                    max_size = gr.Slider(128, 1024, value=default_max_size, step=32,
                                         label="max side (px)", scale=2,
                                         info="the upload is downscaled to this size")
                    run_btn = gr.Button("smooth", variant="primary", scale=1, min_width=120)

                groups, comps = {}, {}
                for key, algo in ALGORITHMS.items():
                    with gr.Group(visible=(key == algo_choices[0][1]),
                                  elem_classes=["param-grid"]) as g:
                        for p in algo.params:
                            if p.is_choice:
                                comps[(key, p.key)] = gr.Radio(
                                    choices=list(p.choices), value=p.default,
                                    label=p.label, elem_classes=["row-options"])
                            else:
                                slider_kwargs = {}
                                if p.integer:
                                    slider_kwargs["precision"] = 0
                                comps[(key, p.key)] = gr.Slider(
                                    minimum=p.minimum, maximum=p.maximum, value=p.default,
                                    step=p.step, label=p.label, **slider_kwargs)
                    groups[key] = g

            info_md = gr.Markdown(elem_classes=["metric-line"])

            param_inputs = [comps[pair] for pair in PARAM_ORDER]

            def _toggle(selected):
                return [gr.update(visible=(k == selected)) for k in ALGORITHMS]

            def _apply_preset(selected, preset):
                updates = []
                for k, algo in ALGORITHMS.items():
                    vals = algo.resolve(preset)
                    for p in algo.params:
                        upd = gr.update(value=vals[p.key]) if k == selected else gr.update()
                        updates.append(upd)
                return updates

            # the sliders must start at the values of the selected preset
            demo.load(_apply_preset, inputs=[algo_radio, preset_radio],
                      outputs=param_inputs)
            algo_radio.change(_toggle, inputs=algo_radio, outputs=list(groups.values()))
            preset_radio.change(_apply_preset, inputs=[algo_radio, preset_radio],
                                outputs=param_inputs)
            run_btn.click(run_single,
                          inputs=[img_in, algo_radio, preset_radio, max_size] + param_inputs,
                          outputs=[img_out, img_res, info_md])

        with gr.Tab("Compare"):
            # one-click comparison: no parameter controls, every method runs
            # with its tuned preset (see configs.params.COMPARE_PRESET)
            with gr.Row(equal_height=False):
                with gr.Column(scale=2, min_width=240):
                    cmp_in = gr.Image(label="input", type="numpy", height=240,
                                      placeholder="Drop an image here, or click to upload")
                    if examples:
                        gr.Examples(examples=examples, inputs=cmp_in, label="examples")
                    cmp_btn = gr.Button("run all", variant="primary")
                with gr.Column(scale=5, min_width=380):
                    cmp_img = gr.Image(label="comparison", height=520)

            cmp_table = gr.Markdown()

            cmp_btn.click(run_compare,
                          inputs=[cmp_in],
                          outputs=[cmp_img, cmp_table])

        with gr.Tab("About"):
            gr.Markdown(about_md())

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Texture smoothing demo UI")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--share", action="store_true", help="public Gradio link")
    parser.add_argument("--max-size", type=int, default=UI_MAX_SIZE,
                        help="default 'max side' of the interactive UI")
    parser.add_argument("--force-light", action="store_true",
                        help="keep the light palette even in a dark-mode browser "
                             "(used for the report screenshots)")
    args = parser.parse_args()

    demo = build_ui(default_max_size=args.max_size)
    launch_kwargs = dict(server_name=args.host, server_port=args.port, share=args.share,
                         js=EN_TOOLTIPS_JS)
    if gradio_major() >= 6:
        launch_kwargs["theme"] = gr.themes.Soft()
        launch_kwargs["css"] = ui_css(force_light=args.force_light)
    demo.queue().launch(**launch_kwargs)


if __name__ == "__main__":
    main()