"""Tools `assess_quality` and `best_frame_from_video`: blur, exposure, glare.

Blur is judged with the Crete-Roffet "blur effect" (0 = sharp, 1 = fully blurred): it
compares the image with a re-blurred copy of itself, so it does not depend on how much
texture the surface has. The Laplacian variance is still reported as `blur_score`, but it
is unusable as an absolute threshold: sharp photos of smooth concrete score ~40-200, sharp
asphalt ~5000, and a motion-blurred asphalt frame still scores 271.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from vision.io import to_working, working_copy

DARK_LEVEL = 10      # gray value counted as "black"
BRIGHT_LEVEL = 245   # gray value counted as "white"
GLARE_LEVEL = 250    # HSV value (max of B, G, R) counted as saturated highlight
BLUR_FILTER = 11     # re-blur filter length for the blur effect; keep fixed to compare images
DETAIL_CROP = 1024   # full-resolution centre crop for `detail_blur_effect`

# Verdict priority: lighting problems first, because they also distort the blur metrics
# and the fix is different (add light / shade the surface, not "hold still").
PRIORITY = ("dark", "overexposed", "glare", "blurry")

HINTS = {
    "ok": "Image quality is fine.",
    "dark": "Too dark: add light or use the phone torch, and avoid shadows on the crack.",
    "overexposed": "Overexposed: avoid direct sun or reduce exposure (tap the crack to set focus/exposure).",
    "glare": "Glare spot: change the angle slightly or shade the surface so no area is bright white.",
    "blurry": "Blurry: hold the phone still, tap the crack to focus, and retake (or record a short video).",
}


@dataclass(frozen=True)
class QualityThresholds:
    """All limits in one place. Defaults calibrated in docs/progress.md (2026-10-11)."""
    blur_effect: float = 0.33    # above -> blurry
    dark_mean: float = 40.0      # mean gray below -> dark
    dark_ratio: float = 0.40     # or this share of pixels below DARK_LEVEL
    bright_mean: float = 225.0   # mean gray above -> overexposed
    bright_ratio: float = 0.30   # or this share of pixels above BRIGHT_LEVEL
    glare_ratio: float = 0.02    # share of saturated pixels above -> glare


DEFAULT_THRESHOLDS = QualityThresholds()


def blur_effect(gray: np.ndarray, h_size: int = BLUR_FILTER) -> tuple[float, list[float]]:
    """No-reference blur metric (Crete et al., SPIE 2007), 0 = sharp ... 1 = blurred.

    Re-blur the image with a 1-D box filter along each axis and measure how much of the
    gradient survives. A sharp image loses a lot (high-frequency edges disappear); an
    already-blurred one loses little. Returns (max over axes, [vertical, horizontal]).
    Matches `skimage.measure.blur_effect` but uses OpenCV filters.
    """
    f = gray.astype(np.float32) / 255.0
    eps = np.float32(np.spacing(1))
    per_axis = []
    for ksize, (dx, dy) in (((1, h_size), (0, 1)), ((h_size, 1), (1, 0))):  # axis 0, axis 1
        soft = cv2.blur(f, ksize, borderType=cv2.BORDER_REFLECT)
        d_img = np.abs(cv2.Sobel(f, cv2.CV_32F, dx, dy, ksize=3, borderType=cv2.BORDER_REFLECT))
        d_soft = np.abs(cv2.Sobel(soft, cv2.CV_32F, dx, dy, ksize=3, borderType=cv2.BORDER_REFLECT))
        d_img = np.maximum(d_img, eps)[2:-1, 2:-1]
        d_soft = np.maximum(d_soft, eps)[2:-1, 2:-1]
        m1 = float(d_img.sum(dtype=np.float64))
        m2 = float(np.maximum(d_img - d_soft, 0).sum(dtype=np.float64))
        per_axis.append(abs(m1 - m2) / m1)
    return max(per_axis), per_axis


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def detail_blur_effect(img: np.ndarray, size: int = DETAIL_CROP) -> float:
    """Blur effect of a full-resolution centre crop: focus at the scale cracks are measured.

    Downscaling hides blur (a sigma-3 blur on a 12MP photo still passes on the working
    copy), so this is reported separately. Phone photos are naturally soft per pixel
    (sharp dataset photos score 0.28-0.45 here), so it has its own, not-yet-set limit.
    """
    h, w = img.shape[:2]
    s = min(size, h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return blur_effect(cv2.cvtColor(img[y:y + s, x:x + s], cv2.COLOR_BGR2GRAY))[0]


def _valid_mask(shape, ignore_boxes, scale):
    """Pixels to use for exposure/glare; `ignore_boxes` are full-resolution (x, y, w, h)."""
    valid = np.ones(shape, bool)
    for x, y, w, h in ignore_boxes or ():
        (x0, y0), (x1, y1) = to_working([[x - 0.5, y - 0.5], [x + w - 0.5, y + h - 0.5]], scale)
        valid[max(int(np.floor(y0 + 0.5)), 0):max(int(np.ceil(y1 + 0.5)), 0),
              max(int(np.floor(x0 + 0.5)), 0):max(int(np.ceil(x1 + 0.5)), 0)] = False
    return valid


def assess_quality(img: np.ndarray, thresholds: QualityThresholds = DEFAULT_THRESHOLDS,
                   ignore_boxes=None) -> dict:
    """Tool `assess_quality`: is this photo good enough to measure cracks on?

    Runs on the working copy (longest side 1600 px) so scores are comparable between
    photos. `ignore_boxes` (full-resolution x, y, w, h), e.g. the white marker paper,
    are left out of the exposure and glare statistics.

    Returns blur_score (Laplacian variance), blur_effect, detail_blur_effect (informational),
    mean_brightness, dark_ratio, bright_ratio, glare_ratio, verdict
    (ok | dark | overexposed | glare | blurry), problems (all failed checks, most important
    first), reasons, hint, analysed_size, thresholds.
    """
    t = thresholds
    small, scale = working_copy(img)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    value = small.max(axis=2)  # HSV "V" channel, without the full HSV conversion

    valid = _valid_mask(gray.shape, ignore_boxes, scale)
    g = gray[valid] if not valid.all() else gray
    v = value[valid] if not valid.all() else value
    if g.size == 0:
        raise ValueError("ignore_boxes cover the whole image")

    blur, _ = blur_effect(gray)
    m = {
        "blur_score": round(laplacian_variance(gray), 1),
        "blur_effect": round(blur, 4),
        "detail_blur_effect": round(detail_blur_effect(img), 4),
        "mean_brightness": round(float(g.mean()), 1),
        "dark_ratio": round(float((g < DARK_LEVEL).mean()), 4),
        "bright_ratio": round(float((g > BRIGHT_LEVEL).mean()), 4),
        "glare_ratio": round(float((v > GLARE_LEVEL).mean()), 4),
    }

    failed = {}
    if m["mean_brightness"] < t.dark_mean or m["dark_ratio"] > t.dark_ratio:
        failed["dark"] = (f"mean brightness {m['mean_brightness']:.0f} (min {t.dark_mean:.0f}), "
                          f"{m['dark_ratio']:.0%} near-black pixels (max {t.dark_ratio:.0%})")
    if m["mean_brightness"] > t.bright_mean or m["bright_ratio"] > t.bright_ratio:
        failed["overexposed"] = (f"mean brightness {m['mean_brightness']:.0f} (max {t.bright_mean:.0f}), "
                                 f"{m['bright_ratio']:.0%} near-white pixels (max {t.bright_ratio:.0%})")
    if m["glare_ratio"] > t.glare_ratio and "overexposed" not in failed:
        failed["glare"] = f"{m['glare_ratio']:.1%} saturated highlight pixels (max {t.glare_ratio:.0%})"
    if m["blur_effect"] > t.blur_effect:
        failed["blurry"] = f"blur effect {m['blur_effect']:.2f} (max {t.blur_effect:.2f}; 0 = sharp, 1 = blurred)"

    problems = [p for p in PRIORITY if p in failed]
    verdict = problems[0] if problems else "ok"
    return {
        **m,
        "verdict": verdict,
        "problems": problems,
        "reasons": [f"{p}: {failed[p]}" for p in problems],
        "hint": HINTS[verdict],
        "analysed_size": [int(gray.shape[1]), int(gray.shape[0])],
        "thresholds": asdict(t),
    }


def main(argv=None):
    """Print quality scores: `python -m vision.quality photo.jpg video.mp4 [--csv out.csv]`."""
    import argparse
    import csv
    from pathlib import Path

    from vision.io import (VIDEO_SUFFIXES, ImageLoadError, VideoLoadError, iter_video_frames,
                           load_image)

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--step", type=int, default=5, help="score every n-th video frame")
    ap.add_argument("--csv", type=Path, help="also write all scores to this CSV file")
    args = ap.parse_args(argv)

    cols = ["blur_effect", "detail_blur_effect", "blur_score", "mean_brightness", "dark_ratio",
            "bright_ratio", "glare_ratio"]
    rows = []
    print(f"{'file':<28}{'frame':>6}  {'verdict':<12}" + "".join(f"{c:>20}" for c in cols))
    for f in args.files:
        try:
            if f.suffix.lower() in VIDEO_SUFFIXES:
                items = ((i, fr) for i, fr in iter_video_frames(f, args.step))
            else:
                items = [("", load_image(f))]
            for idx, img in items:
                q = assess_quality(img)
                rows.append({"file": f.name, "frame": idx, "verdict": q["verdict"], **{c: q[c] for c in cols}})
                print(f"{f.name[:27]:<28}{idx!s:>6}  {q['verdict']:<12}" + "".join(f"{q[c]:>20}" for c in cols))
        except (ImageLoadError, VideoLoadError) as e:
            print(f"ERROR {e}")
    if args.csv and rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
