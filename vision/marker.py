"""Tool `find_scale_marker`: ArUco detection, mm per pixel, tilt and distance checks.

The printed card (`aruco-marker/print.html`) is a DICT_4X4_50 id 0 marker, 50 mm black
square with a 10 mm white margin. Its four corners give the scale: `mm_per_px =
MARKER_MM / side_px`, where MARKER_MM is the side you measured on your print with a ruler.

Detection runs on the full-resolution image (0.24 s at 12 MP, 0.5 s at 50 MP): the scale
error is the corner error divided by the side, so the extra pixels are worth it.

The scale is only valid on the marker's plane and only if the phone was parallel to the
surface. A tilted view shrinks the far edge of the marker, so opposite edges differ:
`tilted=True` means "hold the phone parallel and retake".
"""

from __future__ import annotations

import os

import cv2
import numpy as np

MARKER_ID = 0
MARKER_DICT = cv2.aruco.DICT_4X4_50
DEFAULT_MARKER_MM = 50.0
PAPER_MARGIN = 10.0 / 50.0     # white margin of the printed card, as a share of the marker side

TOO_FAR_PX = 80.0              # side below this -> too_far
GOOD_PX = 150.0                # 150-300 px good, above 300 excellent
EXCELLENT_PX = 300.0
TILT_EDGE_RATIO = 0.10         # opposite edges differ by more than 10% -> tilted
TILT_ANGLE_DEG = 10.0          # or a corner angle is more than 10 degrees off 90

HINTS = {
    "ok": "Scale marker found.",
    "not_found": "No scale marker found: place the printed marker flat beside the crack, fully in view.",
    "too_far": "Marker too small in the photo: move closer (30-50 cm) so it fills more of the frame.",
    "tilted": "Marker seen at an angle: hold the phone parallel to the surface and retake.",
}


def marker_mm_from_env(default: float = DEFAULT_MARKER_MM) -> float:
    """MARKER_MM from the environment (.env), else the nominal 50 mm."""
    value = os.environ.get("MARKER_MM", "").strip()
    return float(value) if value else default


def _detector() -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(MARKER_DICT), params)


_DETECTOR = _detector()


def detect_markers(img: np.ndarray):
    """All DICT_4X4_50 markers: list of (id, corners 4x2 TL TR BR BL as float64)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _DETECTOR.detectMarkers(gray)
    if ids is None:
        return []
    return [(int(i), c.reshape(4, 2).astype(np.float64)) for i, c in zip(ids.ravel(), corners)]


def marker_geometry(corners) -> dict:
    """Edge lengths (top, right, bottom, left), side, tilt measures of a marker quad."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    vec = np.roll(c, -1, axis=0) - c
    edges = np.hypot(vec[:, 0], vec[:, 1])
    angles = []
    for i in range(4):
        a, b = -vec[i - 1], vec[i]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        angles.append(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
    ratio = max(1 - min(edges[0], edges[2]) / max(edges[0], edges[2]),
                1 - min(edges[1], edges[3]) / max(edges[1], edges[3]))
    return {
        "edge_lengths_px": edges.tolist(),
        "side_px": float(edges.mean()),
        "edge_ratio": float(ratio),
        "corner_angles_deg": angles,
        "max_angle_error_deg": float(max(abs(a - 90.0) for a in angles)),
    }


def paper_quad(corners, margin: float = PAPER_MARGIN) -> np.ndarray:
    """Quad of the white card around the marker, in image coordinates (follows tilt)."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H = cv2.getPerspectiveTransform(unit, c)
    grown = np.array([[-margin, -margin], [1 + margin, -margin], [1 + margin, 1 + margin], [-margin, 1 + margin]],
                     np.float32)
    return cv2.perspectiveTransform(grown.reshape(1, 4, 2), H).reshape(4, 2).astype(np.float64)


def quad_bbox(quad, image_shape=None) -> list[int]:
    """Integer box (x, y, w, h) covering a quad, clipped to the image if a shape is given."""
    q = np.asarray(quad, np.float64)
    x0, y0 = np.floor(q.min(axis=0) + 0.5).astype(int)
    x1, y1 = np.ceil(q.max(axis=0) + 0.5).astype(int)
    if image_shape is not None:
        h, w = image_shape[:2]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    return [int(x0), int(y0), int(max(x1 - x0, 0)), int(max(y1 - y0, 0))]


def find_scale_marker(img: np.ndarray, marker_mm: float | None = None, marker_id: int = MARKER_ID) -> dict:
    """Tool `find_scale_marker`: find the printed marker and turn it into a scale.

    `img` is the full-resolution BGR image; `marker_mm` the measured side of the black
    square (default: MARKER_MM from the environment, else 50). If several id-0 markers are
    visible, the largest is used.

    Returns found, verdict (ok | not_found | too_far | tilted), problems, hint, side_px,
    mm_per_px, px_per_mm, size_rating (too_far | small | good | excellent), tilted, too_far,
    edge_lengths_px, edge_ratio, corner_angles_deg, corners (TL TR BR BL), bbox and
    paper_bbox (x, y, w, h; pass paper_bbox to assess_quality's ignore_boxes), paper_quad,
    other_ids (markers of other ids, e.g. a wrong print), marker_mm.
    """
    marker_mm = float(marker_mm) if marker_mm is not None else marker_mm_from_env()
    found = detect_markers(img)
    ours = [c for i, c in found if i == marker_id]
    others = sorted({i for i, _ in found if i != marker_id})
    base = {"found": False, "marker_id": marker_id, "marker_mm": marker_mm, "other_ids": others}
    if not ours:
        hint = HINTS["not_found"]
        if others:
            hint += f" (found marker id {others} instead: print the CrackTrace id 0 marker)"
        return {**base, "verdict": "not_found", "problems": ["not_found"], "hint": hint,
                "side_px": None, "mm_per_px": None, "px_per_mm": None, "size_rating": None,
                "tilted": None, "too_far": None, "corners": None, "bbox": None, "paper_bbox": None,
                "paper_quad": None}

    corners = max(ours, key=lambda c: cv2.contourArea(c.astype(np.float32)))
    geo = marker_geometry(corners)
    side = geo["side_px"]
    tilted = geo["edge_ratio"] > TILT_EDGE_RATIO or geo["max_angle_error_deg"] > TILT_ANGLE_DEG
    too_far = side < TOO_FAR_PX
    rating = ("too_far" if too_far else "small" if side < GOOD_PX else
              "good" if side <= EXCELLENT_PX else "excellent")
    problems = [p for p, bad in (("tilted", tilted), ("too_far", too_far)) if bad]
    verdict = problems[0] if problems else "ok"
    paper = paper_quad(corners)
    return {
        **base,
        "found": True,
        "verdict": verdict,
        "problems": problems,
        "hint": HINTS[verdict],
        "side_px": round(side, 3),
        "mm_per_px": round(marker_mm / side, 6),
        "px_per_mm": round(side / marker_mm, 4),
        "size_rating": rating,
        "tilted": bool(tilted),
        "too_far": bool(too_far),
        "edge_lengths_px": [round(e, 3) for e in geo["edge_lengths_px"]],
        "edge_ratio": round(geo["edge_ratio"], 4),
        "corner_angles_deg": [round(a, 2) for a in geo["corner_angles_deg"]],
        "corners": corners.round(3).tolist(),
        "bbox": quad_bbox(corners, img.shape),
        "paper_bbox": quad_bbox(paper, img.shape),
        "paper_quad": paper.round(2).tolist(),
    }


def marker_visible(img: np.ndarray, marker_id: int = MARKER_ID) -> bool:
    """True if the marker is detected: use as `best_frame_from_video(..., accept=marker_visible)`."""
    return any(i == marker_id for i, _ in detect_markers(img))


def rectify(img: np.ndarray, marker: dict, max_side: int = 12000):
    """Warp the image so the marker plane is seen head-on (marker becomes a square).

    Fixes perspective when the phone was not parallel: after rectifying, one scale
    (`mm_per_px` of the result) is valid everywhere on the surface. The square keeps the
    marker's mean side, so the scale is about the same as before. Returns
    `(rectified, H, info)`, with H mapping original -> rectified pixels.
    """
    if not marker.get("found"):
        raise ValueError("rectify needs a found marker")
    c = np.asarray(marker["corners"], np.float64)
    side = float(marker["side_px"])
    centre = c.mean(axis=0)
    square = centre + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float64) * side / 2
    H = cv2.getPerspectiveTransform(c.astype(np.float32), square.astype(np.float32))
    h, w = img.shape[:2]
    border = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]], np.float64)
    warped = cv2.perspectiveTransform(border.reshape(1, 4, 2), H).reshape(4, 2)
    lo, hi = np.floor(warped.min(axis=0)), np.ceil(warped.max(axis=0))
    size = hi - lo
    if size.max() > max_side:
        raise ValueError(f"rectified image would be {int(size[0])}x{int(size[1])} px; the view is too steep")
    shift = np.array([[1, 0, -lo[0] - 0.5], [0, 1, -lo[1] - 0.5], [0, 0, 1]], np.float64)
    H = shift @ H
    out = cv2.warpPerspective(img, H, (int(size[0]), int(size[1])), flags=cv2.INTER_LINEAR)
    info = {"homography": H.round(8).tolist(), "output_size": [int(size[0]), int(size[1])],
            "side_px": side, "mm_per_px": marker["mm_per_px"]}
    return out, H, info


def main(argv=None):
    """Find the marker: `python -m vision.marker photo.jpg [more.jpg ...] [--marker-mm 49.6]`."""
    import argparse
    import json
    from pathlib import Path

    from dotenv import load_dotenv

    from vision.io import ImageLoadError, load_image

    load_dotenv()   # MARKER_MM from .env
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--marker-mm", type=float)
    args = ap.parse_args(argv)
    keys = ("verdict", "side_px", "mm_per_px", "size_rating", "edge_ratio", "corner_angles_deg", "paper_bbox", "hint")
    for f in args.files:
        try:
            r = find_scale_marker(load_image(f), args.marker_mm)
        except ImageLoadError as e:
            print(f"ERROR {e}")
            continue
        print(f"{f.name}: " + json.dumps({k: r[k] for k in keys if k in r}))


if __name__ == "__main__":
    main()
