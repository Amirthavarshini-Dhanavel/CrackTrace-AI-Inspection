"""Tool `detect_cracks`: crack masks, one entry per crack.

Today this is the classical detector (`detect_cracks_classical`); the U-Net through
`cv2.dnn` is added in Step 3 and the classical one stays as its fallback and baseline.

Classical detector, on the full-resolution image:
1. Hide the marker card (fill it with the surrounding surface colour), so its black
   pattern is never read as cracks.
2. A crack is darker than the surface around it: `cv2.adaptiveThreshold` (mean of a large
   window) marks pixels darker than their surroundings by `k_sigma` x the texture noise.
   The noise is measured on the photo itself (median absolute deviation), so rough asphalt
   needs more contrast than smooth concrete. Two windows (1/25 and 1/8 of the image) are
   combined: a wide crack fills most of the small window and stops looking dark there.
3. `MORPH_CLOSE` joins 1-px gaps. No `MORPH_OPEN`: it deletes 2 px hairlines. Small
   interior holes (stones or grit inside a wide crack) are filled.
4. Keep only long thin components: skeleton length and length / mean width above limits.
   This drops texture specks, stains, holes and aggregate stones.

Window size and minimum length scale with the image size, so the same settings work on
a 1600 px working copy and on a 50 MP photo.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from vision.marker import paper_quad

CLAHE_CLIP = 2.0


@dataclass(frozen=True)
class ClassicalParams:
    """All classical-detector settings. Sizes are shares of the image's longest side."""
    k_sigma: float = 3.0           # darker than the local mean by this many noise sigmas
    window_frac: float = 1 / 25    # adaptive window (65 px at 1600, 327 px at 8160)
    large_window_frac: float | None = 1 / 8   # second window for wide cracks; None = off
    large_extra_sigma: float = 0.5  # the large window must be this much darker (it lets more texture through)
    min_window: int = 31
    min_length_frac: float = 1 / 40  # skeleton length (40 px at 1600, 204 px at 8160)
    min_elongation: float = 8.0    # length / mean width; stones and blobs are ~1-3
    min_contrast: float = 3.5      # mean darkness of a kept component, in noise sigmas (3.2 lets golden texture through)
    strong_contrast: float = 4.5   # below this, a faint component must be up to 4x min length
    faint_length_factor: float = 4.0
    max_hole_frac: float = 0.02    # interior holes up to 2% of the component area are filled
    max_tortuosity: float = 3.0    # skeleton length / extent; noise clumps branch everywhere
    close_px: int = 3
    clahe: bool = False            # see docs/progress.md: CLAHE lowers crack/texture separation
    marker_pad_px: int = 4         # extra pixels hidden around the marker card


DEFAULT_PARAMS = ClassicalParams()


def hide_marker(img: np.ndarray, marker: dict | None, pad_px: int = 4) -> tuple[np.ndarray, np.ndarray | None]:
    """Copy of `img` with the marker card filled by the median colour of a ring around it.

    Returns (image, hidden-area mask or None). The mask is used to blank detections there.
    """
    if not marker or not marker.get("found"):
        return img, None
    quad = np.asarray(marker.get("paper_quad") or paper_quad(marker["corners"]), np.float64)
    centre = quad.mean(axis=0)
    span = np.ptp(quad, axis=0).max()
    grown = centre + (quad - centre) * (1 + 2 * pad_px / max(span, 1))
    hidden = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(hidden, [np.round(grown).astype(np.int32)], 255)
    ring_size = max(int(span * 0.15), 5)
    ring = cv2.dilate(hidden, np.ones((ring_size, ring_size), np.uint8)) & ~hidden
    out = img.copy()
    colour = np.median(img[ring > 0], axis=0) if ring.any() else np.median(img.reshape(-1, img.shape[-1]), axis=0)
    out[hidden > 0] = colour.astype(img.dtype)
    return out, hidden


def noise_sigma(darkness: np.ndarray) -> float:
    """Robust spread of (local mean - pixel): 1.4826 x median absolute deviation."""
    sub = darkness[::4, ::4]
    med = float(np.median(sub))
    return max(1.4826 * float(np.median(np.abs(sub - med))), 0.5)


def fill_small_holes(component: np.ndarray, max_hole: int) -> np.ndarray:
    """Boolean component with interior holes of at most `max_hole` pixels filled."""
    holes = (~component).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    h, w = component.shape
    fill = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        fill[i] = area <= max_hole and x > 0 and y > 0 and x + bw < w and y + bh < h
    return component | fill[lab]


def _extent(component: np.ndarray) -> float:
    """Longest side of the rotated bounding box: how far the component really reaches."""
    ys, xs = np.nonzero(component)
    (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    return float(max(rw, rh)) + 1.0


def _skeleton_length(component: np.ndarray) -> float:
    """Quick length estimate: skeleton pixels, diagonal neighbours counted as sqrt(2)."""
    sk = skeletonize(component)
    n = int(sk.sum())
    if n <= 1:
        return float(n)
    a = sk.astype(np.uint8)
    straight = int((a[:, 1:] & a[:, :-1]).sum() + (a[1:, :] & a[:-1, :]).sum())
    diag = int((a[1:, 1:] & a[:-1, :-1]).sum() + (a[1:, :-1] & a[:-1, 1:]).sum())
    return float(min(straight + diag * np.sqrt(2), n * np.sqrt(2)))


def detect_cracks_classical(img: np.ndarray, marker: dict | None = None,
                            params: ClassicalParams = DEFAULT_PARAMS):
    """Classical crack detector (no model needed).

    `img` is the BGR image (usually full resolution), `marker` the `find_scale_marker`
    result (its card is hidden first). Returns `(result, labels)`: `labels` is an int32
    image, 0 = background, i = crack id i. `result` = {detector, cracks: [{id, bbox,
    area_px, length_px, mean_width_px, elongation, contrast, confidence}], crack_pixels,
    noise_sigma, window_px, params, marker_hidden, image_size}.

    `confidence` (0-1) is a heuristic from contrast and shape, not a probability.
    """
    p = params
    h, w = img.shape[:2]
    longest = max(h, w)
    work, hidden = hide_marker(img, marker, p.marker_pad_px)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work.copy()
    if p.clahe:
        gray = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8)).apply(gray)

    g = gray.astype(np.float32)
    window = max(p.min_window, int(longest * p.window_frac)) | 1
    # Same as cv2.adaptiveThreshold(MEAN_C, THRESH_BINARY_INV) with C = k * sigma, but in units
    # of noise sigma, so the two windows can be combined and reused for the contrast score.
    darkness = cv2.blur(g, (window, window), borderType=cv2.BORDER_REFLECT) - g
    sigma = noise_sigma(darkness)
    z = darkness / sigma
    large_window = None
    if p.large_window_frac:
        large_window = max(window, int(longest * p.large_window_frac)) | 1
        dark_large = cv2.blur(g, (large_window, large_window), borderType=cv2.BORDER_REFLECT) - g
        z = np.maximum(z, dark_large / noise_sigma(dark_large) - p.large_extra_sigma)
        del dark_large
    mask = (z > p.k_sigma).astype(np.uint8)
    if hidden is not None:
        mask[hidden > 0] = 0
    if p.close_px > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((p.close_px, p.close_px), np.uint8))

    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_length = longest * p.min_length_frac
    labels = np.zeros((h, w), np.int32)
    cracks = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if max(bw, bh) < min_length * 0.7 or area < min_length:
            continue
        sub = comp[y:y + bh, x:x + bw] == i
        contrast = float(z[y:y + bh, x:x + bw][sub].mean())
        if contrast < p.min_contrast:
            continue
        extent = _extent(sub)
        if extent < min_length:
            continue
        sub = fill_small_holes(sub, max(16, int(p.max_hole_frac * area)))
        area = int(sub.sum())
        length = _skeleton_length(sub)
        mean_width = area / max(length, 1.0)
        elongation = length / max(mean_width, 1.0)
        if elongation < p.min_elongation or length > p.max_tortuosity * extent:
            continue
        # texture can line up into a short faint streak; a real faint crack keeps going
        faint = float(np.clip((p.strong_contrast - contrast) / (p.strong_contrast - p.min_contrast), 0, 1))
        if length < min_length * (1 + (p.faint_length_factor - 1) * faint):
            continue
        contrast_score = float(np.clip((contrast - p.min_contrast) / p.min_contrast, 0, 1))
        shape_score = float(np.clip((elongation - p.min_elongation) / (3 * p.min_elongation), 0, 1))
        cid = len(cracks) + 1
        labels[y:y + bh, x:x + bw][sub] = cid
        cracks.append({
            "id": cid,
            "bbox": [x, y, bw, bh],
            "area_px": area,
            "length_px": round(length, 1),
            "mean_width_px": round(mean_width, 2),
            "elongation": round(elongation, 1),
            "contrast": round(contrast, 2),
            "confidence": round(0.5 * contrast_score + 0.5 * shape_score, 3),
        })

    result = {
        "detector": "classical",
        "cracks": cracks,
        "crack_pixels": int((labels > 0).sum()),
        "noise_sigma": round(sigma, 3),
        "window_px": window,
        "large_window_px": large_window,
        "min_length_px": round(min_length, 1),
        "params": asdict(p),
        "marker_hidden": hidden is not None,
        "image_size": [w, h],
    }
    return result, labels


def detect_cracks(img: np.ndarray, marker: dict | None = None, params: ClassicalParams = DEFAULT_PARAMS):
    """Tool `detect_cracks`. Classical detector until the U-Net (Step 3) is available."""
    result, labels = detect_cracks_classical(img, marker, params)
    result["notes"] = ["U-Net model not installed yet; classical detector used"]
    return result, labels


def main(argv=None):
    """Detect cracks: `python -m vision.segment photo.jpg` -> outputs/<name>_mask.png."""
    import argparse
    import json
    import time
    from pathlib import Path

    from vision.io import load_image, save_image
    from vision.marker import find_scale_marker

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--k-sigma", type=float, default=DEFAULT_PARAMS.k_sigma)
    args = ap.parse_args(argv)
    for f in args.files:
        img = load_image(f)
        t = time.perf_counter()
        result, labels = detect_cracks(img, find_scale_marker(img), ClassicalParams(k_sigma=args.k_sigma))
        ms = (time.perf_counter() - t) * 1000
        path = save_image(Path("outputs") / f"{f.stem}_mask.png", np.where(labels > 0, 255, 0).astype(np.uint8))
        print(f"{f.name}: {len(result['cracks'])} cracks in {ms:.0f} ms, mask {path}")
        for c in result["cracks"]:
            print("  " + json.dumps(c))


if __name__ == "__main__":
    main()
