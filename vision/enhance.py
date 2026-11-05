"""Tool `enhance`: CLAHE, denoising, crop and zoom with mapping back to the full image.

Used when a detection is unsure: crop the region around it, clean it up, enlarge it and
detect again. Order: crop -> denoise -> CLAHE -> zoom. Denoising before zooming is
cheaper and does not enlarge the noise first; CLAHE before zooming keeps its tiles
relative to the real surface.

Default is denoise + zoom, without CLAHE: on the golden images CLAHE stretches the
surface texture as much as the crack (crack contrast / texture spread drops 12.3 -> 5.0),
while denoising improves it (12.3 -> 15.4). CLAHE stays available for washed-out photos
and for display; whether it helps the detector is checked once detect_cracks exists.

Every result says exactly how the output relates to the full-resolution image:
`full = (out + 0.5) / scale - 0.5 + offset` (see `to_full_coords`). Lengths and widths
measured on the output divide by `scale`.
"""

from __future__ import annotations

import cv2
import numpy as np

from vision.io import to_full, to_working

METHODS = ("denoise", "clahe", "zoom")
CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)
DENOISE_H = 6                     # filter strength; higher removes more noise and more detail
DENOISE_MAX_PIXELS = 4_000_000    # ~0.56 s per megapixel: run on crops, never on a 50MP photo
ZOOM_TARGET_SIDE = 1024           # auto zoom makes the crop's longest side about this long
ZOOM_MAX = 4.0
PAD_FRACTION = 0.15               # padding around the box, as a share of its size
PAD_MIN_PX = 16


def clahe(img: np.ndarray, clip_limit: float = CLAHE_CLIP, tiles=CLAHE_TILES) -> np.ndarray:
    """Local contrast boost on the lightness channel only (colours unchanged)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(img: np.ndarray, h: float = DENOISE_H) -> np.ndarray:
    """Non-local means denoising. Refuses large images: crop first."""
    if img.shape[0] * img.shape[1] > DENOISE_MAX_PIXELS:
        raise ValueError(f"denoise on {img.shape[1]}x{img.shape[0]} would be slow; pass a region "
                         f"(max {DENOISE_MAX_PIXELS / 1e6:.0f} MP)")
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def padded_region(box, image_shape, pad_fraction: float = PAD_FRACTION, pad_min: int = PAD_MIN_PX):
    """Box (x, y, w, h) grown by padding and clipped to the image: integer (x0, y0, x1, y1)."""
    x, y, w, h = box
    if w <= 0 or h <= 0:
        raise ValueError(f"empty box {box}")
    px = max(pad_min, pad_fraction * w)
    py = max(pad_min, pad_fraction * h)
    H, W = image_shape[:2]
    x0, y0 = max(int(np.floor(x - px)), 0), max(int(np.floor(y - py)), 0)
    x1, y1 = min(int(np.ceil(x + w + px)), W), min(int(np.ceil(y + h + py)), H)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box {box} is outside the {W}x{H} image")
    return x0, y0, x1, y1


def auto_zoom(width: int, height: int, target: int = ZOOM_TARGET_SIDE, max_zoom: float = ZOOM_MAX) -> float:
    """Enlarge small crops up to `target` px on the longest side; never shrink."""
    return float(min(max(target / max(width, height), 1.0), max_zoom))


def enhance(img: np.ndarray, region=None, methods=("denoise", "zoom"), zoom: float | None = None,
            pad_fraction: float = PAD_FRACTION):
    """Tool `enhance`: crop a region, then denoise / CLAHE / zoom it.

    `img` is the full-resolution image. `region` is a box (x, y, w, h) in full-resolution
    pixels (e.g. a crack's bbox from detect_cracks); it gets padding and is clipped to the
    image. Without a region the whole image is used. `methods` is any subset of
    ("denoise", "clahe", "zoom"); they always run in that order. `zoom` overrides the
    automatic factor.

    Returns `(result, out_image)`; result = {method, methods, region, offset, scale,
    input_size, output_size, notes}. `region` is the actual crop [x, y, w, h].
    """
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}; use {METHODS}")
    H, W = img.shape[:2]
    x0, y0, x1, y1 = padded_region(region, img.shape, pad_fraction) if region is not None else (0, 0, W, H)
    out = img[y0:y1, x0:x1].copy()
    applied, notes = [], []

    if "denoise" in methods:
        if out.shape[0] * out.shape[1] > DENOISE_MAX_PIXELS:
            notes.append(f"denoise skipped: {out.shape[1]}x{out.shape[0]} region is over "
                         f"{DENOISE_MAX_PIXELS / 1e6:.0f} MP; pass a smaller region")
        else:
            out = denoise(out)
            applied.append("denoise")
    if "clahe" in methods:
        out = clahe(out)
        applied.append("clahe")
    scale = 1.0
    if "zoom" in methods:
        scale = float(zoom) if zoom is not None else auto_zoom(x1 - x0, y1 - y0)
        if scale <= 0:
            raise ValueError("zoom must be > 0")
        if scale != 1.0:
            # fx/fy (not dsize) so both axes use exactly `scale` and points map back exactly.
            interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
            out = cv2.resize(out, (0, 0), fx=scale, fy=scale, interpolation=interp)
        applied.append("zoom")

    result = {
        "method": "+".join(applied) or "crop",
        "methods": applied,
        "region": [x0, y0, x1 - x0, y1 - y0],
        "offset": [x0, y0],
        "scale": round(scale, 6),
        "input_size": [W, H],
        "output_size": [int(out.shape[1]), int(out.shape[0])],
        "notes": notes,
    }
    return result, out


def to_full_coords(points, result) -> np.ndarray:
    """Points (x, y) on an `enhance` output -> full-resolution image points."""
    return to_full(points, result["scale"]) + np.asarray(result["offset"], np.float64)


def to_enhanced_coords(points, result) -> np.ndarray:
    """Full-resolution points -> points on the `enhance` output."""
    return to_working(np.asarray(points, np.float64) - np.asarray(result["offset"], np.float64), result["scale"])


def box_to_full(box, result):
    """Box (x, y, w, h) found on the enhanced image -> full-resolution box (x, y, w, h)."""
    x, y, w, h = box
    (fx0, fy0), (fx1, fy1) = to_full_coords([[x - 0.5, y - 0.5], [x + w - 0.5, y + h - 0.5]], result)
    return [fx0 + 0.5, fy0 + 0.5, fx1 - fx0, fy1 - fy0]


def main(argv=None):
    """Try enhance on a photo: `python -m vision.enhance photo.jpg --box X Y W H [--methods denoise clahe zoom]`.

    Saves outputs/<name>_enhanced.jpg and outputs/<name>_before_after.jpg (crop | enhanced).
    Without --box, a box in the middle of the photo is used.
    """
    import argparse
    import time
    from pathlib import Path

    from vision.io import load_image, save_image

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--methods", nargs="+", default=["denoise", "zoom"], choices=METHODS)
    ap.add_argument("--zoom", type=float)
    args = ap.parse_args(argv)

    img = load_image(args.image)
    H, W = img.shape[:2]
    box = args.box or [W * 3 // 8, H * 3 // 8, W // 4, H // 4]
    t = time.perf_counter()
    result, out = enhance(img, box, args.methods, zoom=args.zoom)
    ms = (time.perf_counter() - t) * 1000
    print(f"{args.image.name}: {result['method']} on region {result['region']} -> "
          f"{result['output_size'][0]}x{result['output_size'][1]} (scale {result['scale']:g}) in {ms:.0f} ms")
    for note in result["notes"]:
        print(f"  note: {note}")

    x, y, w, h = result["region"]
    before = cv2.resize(img[y:y + h, x:x + w], (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
    stem = Path("outputs") / args.image.stem
    print(f"  saved {save_image(f'{stem}_enhanced.jpg', out)}")
    print(f"  saved {save_image(f'{stem}_before_after.jpg', np.hstack([before, out]))}")


if __name__ == "__main__":
    main()
