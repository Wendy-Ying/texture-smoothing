"""Extract the example texture images used in lecture W3 into ``data/reference/``.

The lecture slides embed the original test images of the papers (mosaic,
cross-stitch, embroidery...).  Re-running this script reproduces exactly the
files used in the demo, so nothing depends on a manual download.
Needs only ``pypdf`` + ``Pillow``::

    python -m pip install pypdf
    python scripts/extract_slide_images.py

The extracted images come from the course slides and are kept for **local
testing / demonstration only**; the report should refer to them as
"images from lecture W3 (originally from Xu et al. 2012 / Karacan et al. 2013)".
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.params import FIGURES_DIR, REFERENCE_DIR, ROOT  # noqa: E402

DEFAULT_SLIDES = ROOT.parent / "slides" / "W3-Texture smoothing.pdf"

#: slide number -> index of the embedded image to keep
SLIDE_PAGES = {8: 0, 9: 0, 55: 0, 56: 0, 59: 0, 68: 0, 75: 0}


def extract(slides: Path, out_dir: Path) -> list[Path]:
    import pypdf

    out_dir.mkdir(parents=True, exist_ok=True)
    reader = pypdf.PdfReader(str(slides))
    written = []
    for page_number, image_index in SLIDE_PAGES.items():
        images = list(reader.pages[page_number - 1].images)
        if image_index >= len(images):
            print(f"slide {page_number}: no image {image_index}, skipped")
            continue
        pil = Image.open(io.BytesIO(images[image_index].data)).convert("RGB")
        target = out_dir / f"w3_slide{page_number:03d}.png"
        pil.save(target)
        written.append(target)
        print(f"wrote {target}  {pil.size[0]}x{pil.size[1]}")

    # drop extractions that are not part of the current page list, and the old
    # contact-sheet location (it now lives in results/figures/)
    keep = {p.name for p in written}
    for stale in list(out_dir.glob("w3_slide*.png")) + list(out_dir.glob("_sheet.png")):
        if stale.name not in keep:
            stale.unlink()
            print(f"removed stale {stale}")
    return written


def contact_sheet(paths: list[Path], target: Path, cols: int = 4, cell: int = 260) -> Path:
    tiles = []
    for path in paths:
        im = Image.open(path)
        im.thumbnail((cell, cell))
        tiles.append((path.stem, im.copy()))
    if not tiles:
        raise SystemExit("nothing to show")
    tw = max(t.width for _, t in tiles) + 10
    th = max(t.height for _, t in tiles) + 26
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (label, tile) in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet.paste(tile, (c * tw + 5, r * th + 5))
        draw.text((c * tw + 5, r * th + tile.height + 8), label, fill="black")
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)
    print("wrote", target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slides", type=Path, default=DEFAULT_SLIDES)
    parser.add_argument("--out", type=Path, default=REFERENCE_DIR)
    args = parser.parse_args()
    if not args.slides.exists():
        raise SystemExit(f"slide deck not found: {args.slides}")
    paths = extract(args.slides, args.out)
    if paths:
        # the contact sheet is a *result*: keep it out of the data folder so
        # that the benchmark only ever sees the extracted images
        contact_sheet(paths, FIGURES_DIR / "reference_sheet.png")


if __name__ == "__main__":
    main()