"""Tool `measure_crack`: length and width of each crack, in pixels and millimetres.

Per crack (one mask component):
1. **Clean** the mask: `MORPH_CLOSE` joins 1-px gaps, small specks are dropped. No
   `MORPH_OPEN`: a 3x3 opening deletes every crack narrower than 3 px.
2. **Centerline**: `skimage.morphology.skeletonize`, traced into branches between tips and
   junctions. Short side branches (spurs from ragged edges) are pruned.
3. **Width** at each centerline pixel from `cv2.distanceTransform` of the mask upsampled
   2x (nearest). On the 2x grid every crack has an even width, and for even widths the
   centre distance equals half the width exactly, so `width_px = distance on the 2x grid`.
   Reported max width = 95th percentile (the single largest value is noise, and sits at
   junctions); mean width = area / length.
4. **Length**: each branch is smoothed with `cv2.approxPolyDP` (1 px) and summed; tips are
   extended by the local half-width, because the centerline stops one radius short of
   the crack end.
5. **Resolution guard**: max width under 3 px -> `too_thin_for_photo` (the width is then
   mostly pixel rounding; the agent asks for a closer photo).

Millimetres are only reported when `mm_per_px` (from `find_scale_marker`) is given.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

MIN_RELIABLE_WIDTH_PX = 3.0
WIDTH_PERCENTILE = 95
CLOSE_PX = 3
MIN_AREA_PX = 20
POLY_EPSILON_PX = 1.0
SPUR_FACTOR = 1.5          # side branch shorter than 1.5 x the local width at its junction -> spur

_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def clean_mask(mask: np.ndarray, close_px: int = CLOSE_PX, min_area: int = MIN_AREA_PX) -> np.ndarray:
    """0/255 uint8 mask: small gaps closed, components under `min_area` pixels removed."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if close_px > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[comp], 255, 0).astype(np.uint8)


def width_map_2x(mask: np.ndarray) -> np.ndarray:
    """Distance transform of the 2x upsampled mask: value at a centre pixel = width in px."""
    up = cv2.resize((mask > 0).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    return cv2.distanceTransform(up, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def widths_at(dist2x: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Width (px) at original pixels (ys, xs): max over their 2x2 block on the 2x grid."""
    y2, x2 = 2 * ys, 2 * xs
    return np.maximum.reduce([dist2x[y2, x2], dist2x[y2 + 1, x2], dist2x[y2, x2 + 1], dist2x[y2 + 1, x2 + 1]])


def _neighbour_count(sk: np.ndarray) -> np.ndarray:
    a = sk.astype(np.uint8)
    return cv2.filter2D(a, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - a


def _order_path(pixels: set) -> tuple[list, bool]:
    """Order the pixels of a simple 8-connected path from one end to the other.

    Returns (path, is_loop); a loop (no end pixel) starts anywhere."""
    def nbrs(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in _NEIGHBOURS if (p[0] + dy, p[1] + dx) in pixels]

    start = next((p for p in pixels if len(nbrs(p)) <= 1), None)
    is_loop = start is None and len(pixels) > 2
    if start is None:
        start = next(iter(pixels))
    path, seen = [start], {start}
    while True:
        options = [q for q in nbrs(path[-1]) if q not in seen]
        if not options:
            break
        # prefer the 4-neighbour on staircase corners, so the path does not skip pixels
        options.sort(key=lambda q: abs(q[0] - path[-1][0]) + abs(q[1] - path[-1][1]))
        path.append(options[0])
        seen.add(options[0])
    return path, is_loop


def trace_skeleton(sk: np.ndarray) -> dict:
    """Split a skeleton into branches.

    Returns {branches: [{pixels (N,2) y,x ordered, ends: [node, node]}], nodes: {id: {kind,
    yx}}}. Node kinds: "tip" (crack end) or "junction" (cluster of pixels with 3+ neighbours).
    """
    sk = sk.astype(bool)
    nc = _neighbour_count(sk)
    junction_px = sk & (nc >= 3)
    nj, jlab = cv2.connectedComponents(junction_px.astype(np.uint8), connectivity=8)
    nodes = {}
    for j in range(1, nj):
        ys, xs = np.nonzero(jlab == j)
        nodes[f"j{j}"] = {"kind": "junction", "yx": [float(ys.mean()), float(xs.mean())]}

    body = sk & ~junction_px
    nb, blab = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
    branches = []
    h, w = sk.shape
    for b in range(1, nb):
        ys, xs = np.nonzero(blab == b)
        path, is_loop = _order_path(set(zip(ys.tolist(), xs.tolist())))
        if is_loop:
            branches.append({"pixels": np.array(path + path[:1], np.int64), "ends": [None, None]})
            continue
        ends = []
        for end in (path[0], path[-1]):
            touching = {int(jlab[end[0] + dy, end[1] + dx]) for dy, dx in _NEIGHBOURS
                        if 0 <= end[0] + dy < h and 0 <= end[1] + dx < w and jlab[end[0] + dy, end[1] + dx] > 0}
            if touching:
                ends.append(f"j{min(touching)}")
            else:
                tip = f"t{len(nodes)}"
                nodes[tip] = {"kind": "tip", "yx": [float(end[0]), float(end[1])]}
                ends.append(tip)
        branches.append({"pixels": np.array(path, np.int64), "ends": ends})
    return {"branches": branches, "nodes": nodes}


def _polyline_length(points_yx: np.ndarray) -> float:
    if len(points_yx) < 2:
        return 0.0
    pts = points_yx[:, ::-1].astype(np.float32).reshape(-1, 1, 2)
    # approxPolyDP on an open curve whose ends coincide drops the closing segment (a r=60
    # ring measured 3% short), so loops are simplified as closed polygons
    closed = len(pts) > 3 and np.array_equal(pts[0], pts[-1])
    if closed:
        pts = pts[:-1]
    approx = cv2.approxPolyDP(pts, POLY_EPSILON_PX, closed)
    return float(cv2.arcLength(approx, closed))


def _branch_points(branch, nodes) -> np.ndarray:
    """Branch pixels with the junction centres added at the ends, so branches meet."""
    pts = branch["pixels"].astype(np.float64)
    a, b = branch["ends"]
    if a and nodes[a]["kind"] == "junction":
        pts = np.vstack([nodes[a]["yx"], pts])
    if b and nodes[b]["kind"] == "junction":
        pts = np.vstack([pts, nodes[b]["yx"]])
    return pts


def centerline(mask: np.ndarray) -> np.ndarray:
    """Boolean one-pixel centerline of a mask (scikit-image skeletonize)."""
    return skeletonize(np.asarray(mask) > 0)


def measure_mask(mask: np.ndarray, mm_per_px: float | None = None, crack_id: int | None = None,
                 prune: bool = True) -> tuple[dict, np.ndarray]:
    """Measure one crack mask (any non-zero pixel is crack; usually one component).

    Returns `(result, skeleton)`: result = {crack_id, length_px, max_width_px,
    mean_width_px, median_width_px, width_percentiles_px, area_px, branches, tips,
    junctions, spurs_removed, too_thin_for_photo, scale_known, mm_per_px, length_mm,
    max_width_mm, mean_width_mm, median_width_mm}; the skeleton (bool, pruned) is for the overlay.
    """
    m = (np.asarray(mask) > 0)
    area = int(m.sum())
    sk = centerline(m)
    dist2x = width_map_2x(m)
    graph = trace_skeleton(sk)
    branches, nodes = graph["branches"], graph["nodes"]

    spurs = 0
    if prune:
        changed = True
        while changed and len(branches) > 1:
            changed = False
            degree = {}
            for br in branches:
                for e in br["ends"]:
                    degree[e] = degree.get(e, 0) + 1
            for br in branches:
                kinds = sorted(nodes[e]["kind"] if e else "loop" for e in br["ends"])
                if kinds != ["junction", "tip"]:
                    continue
                j = br["ends"][0] if nodes[br["ends"][0]]["kind"] == "junction" else br["ends"][1]
                if degree[j] < 3:
                    continue
                jy, jx = (int(round(v)) for v in nodes[j]["yx"])
                local_w = float(widths_at(dist2x, np.array([jy]), np.array([jx]))[0])
                if _polyline_length(_branch_points(br, nodes)) < SPUR_FACTOR * max(local_w, 2.0):
                    branches = [b for b in branches if b is not br]
                    spurs += 1
                    changed = True
                    break
        kept = np.zeros_like(sk)
        for br in branches:
            kept[br["pixels"][:, 0], br["pixels"][:, 1]] = True
        junction_px = sk & (_neighbour_count(sk) >= 3)
        sk = kept | (junction_px & (cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))

    length = sum(_polyline_length(_branch_points(br, nodes)) for br in branches)
    tips = {e for br in branches for e in br["ends"] if e and nodes[e]["kind"] == "tip"}
    for t in tips:
        ty, tx = (int(v) for v in nodes[t]["yx"])
        length += float(widths_at(dist2x, np.array([ty]), np.array([tx]))[0]) / 2.0
    if not branches and area:
        length = 1.0

    on_branch = np.zeros_like(sk)
    for br in branches:
        on_branch[br["pixels"][:, 0], br["pixels"][:, 1]] = True
    ys, xs = np.nonzero(on_branch)
    widths = widths_at(dist2x, ys, xs) if len(ys) else np.array([float(m.any())])
    max_w = float(np.percentile(widths, WIDTH_PERCENTILE))
    mean_w = area / max(length, 1.0)
    junctions = {e for br in branches for e in br["ends"] if e and nodes[e]["kind"] == "junction"}

    result = {
        "crack_id": crack_id,
        "length_px": round(length, 2),
        "max_width_px": round(max_w, 3),
        "mean_width_px": round(mean_w, 3),
        "median_width_px": round(float(np.median(widths)), 3),
        "width_percentiles_px": {str(q): round(float(np.percentile(widths, q)), 3) for q in (5, 50, 95, 100)},
        "area_px": area,
        "branches": len(branches),
        "tips": len(tips),
        "junctions": len(junctions),
        "spurs_removed": spurs,
        "too_thin_for_photo": max_w < MIN_RELIABLE_WIDTH_PX,
        "scale_known": mm_per_px is not None,
        "mm_per_px": mm_per_px,
    }
    for key in ("length", "max_width", "mean_width", "median_width"):
        result[f"{key}_mm"] = round(result[f"{key}_px"] * mm_per_px, 4) if mm_per_px else None
    return result, sk


def measure_cracks(labels: np.ndarray, mm_per_px: float | None = None, cracks=None, pad: int = 4):
    """Tool `measure_crack` for every crack in a label image (0 = background, i = crack id).

    Works on each crack's bounding box (plus `pad`), so a 50 MP photo is fine. `cracks`
    (the `detect_cracks` list) gives the ids and boxes; without it they are computed.
    Returns `(results, skeleton)` with the skeleton as a full-size bool image.
    """
    labels = np.asarray(labels)
    h, w = labels.shape[:2]
    if cracks is None:
        cracks = []
        for cid in (int(i) for i in np.unique(labels) if i > 0):
            ys, xs = np.nonzero(labels == cid)
            cracks.append({"id": cid, "bbox": [int(xs.min()), int(ys.min()),
                                               int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]})
    skeleton = np.zeros((h, w), bool)
    results = []
    for c in cracks:
        x, y, bw, bh = c["bbox"]
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + bw + pad, w), min(y + bh + pad, h)
        sub = labels[y0:y1, x0:x1] == c["id"]
        r, sk = measure_mask(sub, mm_per_px, crack_id=c["id"])
        r["bbox"] = c["bbox"]
        skeleton[y0:y1, x0:x1] |= sk
        results.append(r)
    return results, skeleton


def main(argv=None):
    """Measure a crack mask image: `python -m vision.measure mask.png [--mm-per-px 0.1667]`."""
    import argparse
    import json
    from pathlib import Path

    from vision.io import load_image

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("mask", type=Path)
    ap.add_argument("--mm-per-px", type=float)
    args = ap.parse_args(argv)
    gray = cv2.cvtColor(load_image(args.mask), cv2.COLOR_BGR2GRAY)
    _, labels = cv2.connectedComponents((clean_mask(gray) > 0).astype(np.uint8), connectivity=8)
    results, _ = measure_cracks(labels, args.mm_per_px)
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "width_percentiles_px"}))


if __name__ == "__main__":
    main()
