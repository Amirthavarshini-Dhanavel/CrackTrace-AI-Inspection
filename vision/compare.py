"""Tool `compare_with_previous`: align an earlier photo of the same crack and measure growth.

1. ORB features on both working copies (fast; the homography is then scaled to full
   resolution), Hamming brute-force matching, Lowe ratio test 0.75. The gray images get
   CLAHE first: smooth concrete is too low in contrast for ORB's FAST corners (0 keypoints
   on the golden surface without it, ~4,600 with it). CLAHE is only used for matching,
   never for detection or measurement.
2. `cv2.findHomography(RANSAC, 5 px)`. Under `MIN_INLIERS` matches agreeing on one
   homography -> `aligned=False` (the agent asks for a photo from a similar position).
3. The previous crack mask is warped into today's photo (as a float, threshold 0.5, so thin
   cracks are not lost to nearest-neighbour rounding) and both masks are measured with
   today's scale. Widths and lengths are then directly comparable.

The marker in each photo can sit in a different place, so alignment uses the surface
texture, not the marker. Widening counts as growth only above a noise floor of
1.5 px x max(1, resolution ratio): two frames of the same crack in our own video differed
by -15% / +25% (0.75-0.95 px) from blur and rounding alone, and a previous photo taken
from twice as far has its mask enlarged 2x, so its edges are only known to ~2 px.
"""

from __future__ import annotations

import cv2
import numpy as np

from vision.io import working_copy
from vision.measure import measure_mask

ORB_FEATURES = 5000
RATIO = 0.75
RANSAC_PX = 5.0
MIN_INLIERS = 30
CLAHE_CLIP = 2.0
WIDTH_NOISE_PX = 1.5         # two separate detections of one crack differ by up to ~1 px (own video)
NEW_CRACK_TOLERANCE_PX = 3   # today's crack pixels further than this from the old crack are "new"


def _scale_matrix(s: float) -> np.ndarray:
    """Full-resolution -> working-copy pixel mapping (pixel-centre convention of vision.io)."""
    return np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1]], np.float64)


def _matching_gray(img: np.ndarray) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8)).apply(gray)


def align_images(prev_img: np.ndarray, now_img: np.ndarray, n_features: int = ORB_FEATURES,
                 ratio: float = RATIO, ransac_px: float = RANSAC_PX, min_inliers: int = MIN_INLIERS) -> dict:
    """Homography mapping full-resolution `prev_img` pixels onto `now_img` pixels.

    Returns {aligned, inliers, matches, keypoints [prev, now], inlier_ratio, homography
    (3x3 list or None), reproj_error_px (median, working-copy px), reason}.
    """
    prev_small, sp = working_copy(prev_img)
    now_small, sn = working_copy(now_img)
    orb = cv2.ORB_create(n_features)
    kp1, d1 = orb.detectAndCompute(_matching_gray(prev_small), None)
    kp2, d2 = orb.detectAndCompute(_matching_gray(now_small), None)
    base = {"aligned": False, "inliers": 0, "matches": 0, "keypoints": [len(kp1), len(kp2)],
            "inlier_ratio": 0.0, "homography": None, "reproj_error_px": None}
    if d1 is None or d2 is None or len(kp1) < 4 or len(kp2) < 4:
        return {**base, "reason": "too few features (blank or blurred surface)"}

    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    base["matches"] = len(good)
    if len(good) < max(min_inliers, 4):
        return {**base, "reason": f"only {len(good)} feature matches (need {min_inliers})"}

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H_small, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if H_small is None:
        return {**base, "reason": "no consistent homography"}
    inl = inl.ravel().astype(bool)
    n_in = int(inl.sum())
    err = np.linalg.norm(cv2.perspectiveTransform(src[inl], H_small) - dst[inl], axis=2)
    H = np.linalg.inv(_scale_matrix(sn)) @ H_small @ _scale_matrix(sp)
    H /= H[2, 2]
    aligned = n_in >= min_inliers
    return {
        **base,
        "aligned": aligned,
        "inliers": n_in,
        "inlier_ratio": round(n_in / len(good), 3),
        "homography": H.round(10).tolist(),
        "reproj_error_px": round(float(np.median(err)), 3) if n_in else None,
        "reason": "ok" if aligned else f"only {n_in} matches agree on one alignment (need {min_inliers})",
    }


def warp_mask(mask: np.ndarray, H, out_shape) -> np.ndarray:
    """Warp a 0/255 mask with homography H into an image of `out_shape`; 0/255 uint8."""
    soft = cv2.warpPerspective((np.asarray(mask) > 0).astype(np.float32), np.asarray(H, np.float64),
                               (out_shape[1], out_shape[0]), flags=cv2.INTER_LINEAR)
    return np.where(soft >= 0.5, 255, 0).astype(np.uint8)


def compare_with_previous(prev_img: np.ndarray, prev_mask: np.ndarray, now_img: np.ndarray,
                          now_mask: np.ndarray, mm_per_px: float | None = None, alignment: dict | None = None):
    """Tool `compare_with_previous`.

    `prev_mask` / `now_mask`: crack masks (non-zero = crack) of the same crack, at the
    resolution of their photos. `mm_per_px` is today's scale. Returns `(result, overlay)`:
    result = {aligned, inliers, reason, prev_max_width_px/_mm, now_max_width_px/_mm,
    width_change_px/_mm, growth_pct, prev_length_mm, now_length_mm, length_change_mm,
    new_length_px/_mm (crack today where there was none before), resolution_ratio (previous
    px -> today's px), width_noise_px, growth_significant (widening above that noise floor),
    alignment}; overlay =
    today's photo with the old crack in blue, today's in red, overlap in magenta.
    """
    al = alignment or align_images(prev_img, now_img)
    result = {"aligned": al["aligned"], "inliers": al["inliers"], "reason": al["reason"], "alignment": al}
    if not al["aligned"]:
        return result, None

    warped_prev = warp_mask(prev_mask, al["homography"], now_img.shape)
    now_bin = np.where(np.asarray(now_mask) > 0, 255, 0).astype(np.uint8)
    prev_m, _ = measure_mask(warped_prev, mm_per_px)
    now_m, _ = measure_mask(now_bin, mm_per_px)

    near_old = cv2.dilate(warped_prev, np.ones((2 * NEW_CRACK_TOLERANCE_PX + 1,) * 2, np.uint8))
    new_part = cv2.bitwise_and(now_bin, cv2.bitwise_not(near_old))
    new_len = measure_mask(new_part, mm_per_px, prune=False)[0]["length_px"] if new_part.any() else 0.0

    pw, nw = prev_m["max_width_px"], now_m["max_width_px"]
    # a previous pixel covers `ratio` of today's pixels, so its mask edges are only known to
    # about that many pixels; growth below the floor is resolution, not the crack
    A = np.asarray(al["homography"], np.float64)
    ratio = float(np.sqrt(abs(np.linalg.det(A[:2, :2] / A[2, 2]))))
    noise_px = WIDTH_NOISE_PX * max(1.0, ratio)
    result.update({
        "resolution_ratio": round(ratio, 3),
        "width_noise_px": round(noise_px, 3),
        "growth_significant": bool(nw - pw > noise_px),
        "prev_max_width_px": pw,
        "now_max_width_px": nw,
        "width_change_px": round(nw - pw, 3),
        "growth_pct": round(100.0 * (nw - pw) / pw, 1) if pw > 0 else None,
        "prev_length_px": prev_m["length_px"],
        "now_length_px": now_m["length_px"],
        "length_change_px": round(now_m["length_px"] - prev_m["length_px"], 2),
        "new_length_px": round(new_len, 2),
        "scale_known": mm_per_px is not None,
    })
    for key in ("prev_max_width", "now_max_width", "width_change", "prev_length", "now_length",
                "length_change", "new_length"):
        result[f"{key}_mm"] = round(result[f"{key}_px"] * mm_per_px, 4) if mm_per_px else None

    overlay = now_img.copy()
    old, new = warped_prev > 0, now_bin > 0
    overlay[old & ~new] = (255, 80, 0)
    overlay[new & ~old] = (0, 0, 255)
    overlay[old & new] = (255, 0, 255)
    overlay = cv2.addWeighted(now_img, 0.4, overlay, 0.6, 0)
    return result, overlay


def main(argv=None):
    """Align two photos: `python -m vision.compare before.jpg after.jpg` -> outputs/<after>_aligned.jpg."""
    import argparse
    import json
    from pathlib import Path

    from vision.io import load_image, save_image

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("previous", type=Path)
    ap.add_argument("current", type=Path)
    args = ap.parse_args(argv)
    prev, now = load_image(args.previous), load_image(args.current)
    al = align_images(prev, now)
    print(json.dumps({k: v for k, v in al.items() if k != "homography"}))
    if al["aligned"]:
        warped = cv2.warpPerspective(prev, np.asarray(al["homography"]), (now.shape[1], now.shape[0]))
        out = save_image(Path("outputs") / f"{args.current.stem}_aligned.jpg", cv2.addWeighted(now, 0.5, warped, 0.5, 0))
        print(f"blend of the warped previous photo and today's photo: {out}")


if __name__ == "__main__":
    main()
