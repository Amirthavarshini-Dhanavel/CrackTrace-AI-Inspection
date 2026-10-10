"""Golden synthetic test images with known crack widths, lengths and marker scale.

Every image is a fake concrete surface with cracks of exactly known geometry and an
ArUco marker (DICT_4X4_50, id 0) of known pixel size, so the vision tools can be checked
against ground truth that is exact rather than hand-labelled.

Usage:
    python tests/make_synthetic.py                # writes tests/golden/
    python tests/make_synthetic.py --out some/dir

For each case <name> the output folder gets:
    <name>.png          BGR image (lossless)
    <name>_mask.png     crack mask, 0 / 255
    <name>_labels.png   crack ids, 0 = background, 1..N = crack id in the JSON
    <name>.json         ground truth (widths/lengths in px and mm, marker corners, expectations)

Output is deterministic (fixed seed per case), so tests regenerate it in memory instead of
committing ~50 MB of PNGs.

Coordinate convention: pixel (x, y) is centred on integer coordinates, so a marker whose
black pixels span columns x0 .. x0+side-1 has its outer edge at x0-0.5 and x0+side-0.5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

SEED = 42
MARKER_ID = 0
MARKER_DICT = cv2.aruco.DICT_4X4_50
MARKER_MM = 50.0  # physical side of the printed marker in the synthetic scene
SIZE = (1600, 1200)  # (width, height), same as the working-copy max side

# cv2.line(thickness=t) and cv2.fillPoly both paint boundary pixels on both edges, so a
# "6 px" line comes out 7 px wide. Cracks are therefore rendered at SUPERSAMPLE x
# resolution and area-averaged down; the mask is every pixel more than half covered.
SUPERSAMPLE = 8
_SHIFT = 4
_FIX = 1 << _SHIFT

CRACK_GRAY = 52
PAPER_BLACK = 35
PAPER_WHITE = 235

DEFAULT_OUT = Path(__file__).resolve().parent / "golden"


# --------------------------------------------------------------------------- surface

def concrete_texture(rng: np.random.Generator, size=SIZE) -> np.ndarray:
    w, h = size
    fine = cv2.GaussianBlur(rng.normal(0.0, 18.0, (h, w)).astype(np.float32), (0, 0), 1.2)
    coarse = rng.normal(0.0, 1.0, (h // 32 + 2, w // 32 + 2)).astype(np.float32)
    coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC) * 9.0
    gray = 150.0 + fine + coarse
    tint = np.array([0.97, 1.0, 1.03], np.float32)
    return gray[..., None] * tint


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- cracks

def crack_coverage(shape, points, widths) -> np.ndarray:
    """Fraction (0..1) of each pixel covered by a polyline crack.

    `widths` is one width per segment (or a single number). Joints are rounded with the
    larger adjacent width so the band has no gaps; the ends are flat.
    """
    h, w = shape
    pts = np.asarray(points, np.float64)
    seg_w = np.broadcast_to(np.asarray(widths, np.float64), (len(pts) - 1,))
    pad = int(np.ceil(seg_w.max())) + 2
    x0 = max(int(np.floor(pts[:, 0].min())) - pad, 0)
    y0 = max(int(np.floor(pts[:, 1].min())) - pad, 0)
    x1 = min(int(np.ceil(pts[:, 0].max())) + pad + 1, w)
    y1 = min(int(np.ceil(pts[:, 1].max())) + pad + 1, h)
    rw, rh = x1 - x0, y1 - y0

    s = SUPERSAMPLE
    big = np.zeros((rh * s, rw * s), np.uint8)
    big_pts = (pts - (x0, y0) + 0.5) * s - 0.5
    # Rasterising at high resolution still adds ~1 big pixel of width; take it back.
    half = (seg_w * s - 1.0) / 2.0

    for i in range(len(big_pts) - 1):
        a, b = big_pts[i], big_pts[i + 1]
        d = b - a
        n = np.array([-d[1], d[0]]) / np.hypot(*d) * half[i]
        quad = np.array([a + n, b + n, b - n, a - n])
        cv2.fillPoly(big, [np.round(quad * _FIX).astype(np.int32)], 255, cv2.LINE_8, _SHIFT)
    for i in range(1, len(big_pts) - 1):
        r = max(half[i - 1], half[i])
        c = np.round(big_pts[i] * _FIX).astype(int)
        cv2.circle(big, (int(c[0]), int(c[1])), int(round(r * _FIX)), 255, -1, cv2.LINE_8, _SHIFT)

    roi = cv2.resize(big, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    out = np.zeros((h, w), np.float32)
    out[y0:y1, x0:x1] = roi
    return out


def crack_truth(crack_id, points, widths, mm_per_px):
    pts = np.asarray(points, np.float64)
    seg_len = np.hypot(*np.diff(pts, axis=0).T)
    seg_w = np.broadcast_to(np.asarray(widths, np.float64), seg_len.shape)
    length_px = float(seg_len.sum())
    max_w = float(seg_w.max())
    mean_w = float((seg_w * seg_len).sum() / length_px)
    return {
        "id": crack_id,
        "points": pts.round(3).tolist(),
        "segment_widths_px": seg_w.tolist(),
        "max_width_px": max_w,
        "mean_width_px": round(mean_w, 4),
        "length_px": round(length_px, 3),
        "max_width_mm": round(max_w * mm_per_px, 4),
        "mean_width_mm": round(mean_w * mm_per_px, 4),
        "length_mm": round(length_px * mm_per_px, 3),
        "too_thin_for_photo": max_w < 3.0,
    }


def hline(x0, x1, y, width):
    """Horizontal crack placed so its edges fall between pixel centres (exact width)."""
    yc = y + (0.5 if width % 2 == 0 else 0.0)
    return [(x0, yc), (x1, yc)]


def angled_line(cx, cy, angle_deg, length):
    a = np.deg2rad(angle_deg)
    u = np.array([np.cos(a), np.sin(a)]) * length / 2.0
    c = np.array([cx, cy], np.float64)
    return [tuple(c - u), tuple(c + u)]


# --------------------------------------------------------------------------- marker

def _quiet_px(side_px: int) -> int:
    return max(side_px // 6, 10)


def _paper_px(side_px: int) -> int:
    return side_px + 2 * _quiet_px(side_px)


def marker_patch(side_px: int):
    """Printed marker on white paper: (patch, quiet-zone width in px)."""
    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICT)
    m = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, side_px)
    quiet = _quiet_px(side_px)
    patch = np.full((side_px + 2 * quiet,) * 2, 255, np.uint8)
    patch[quiet:quiet + side_px, quiet:quiet + side_px] = m
    patch = np.where(patch > 127, PAPER_WHITE, PAPER_BLACK).astype(np.float32)
    return patch, quiet


def _marker_corners_in_patch(side_px, quiet):
    lo, hi = quiet - 0.5, quiet + side_px - 0.5
    return np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], np.float64)  # TL TR BR BL


def paste_marker(img: np.ndarray, side_px: int, top_left, dst_quad=None):
    """Composite a marker into `img` in place. Returns marker info for the JSON.

    `top_left` is the top-left pixel of the paper (quiet zone included). If `dst_quad`
    (TL TR BR BL of the paper, image coords) is given, the paper is perspective-warped
    onto that quad instead, which simulates a tilted phone.
    """
    patch, quiet = marker_patch(side_px)
    n = patch.shape[0]
    corners = _marker_corners_in_patch(side_px, quiet)

    if dst_quad is None:
        x, y = top_left
        img[y:y + n, x:x + n] = patch[..., None]
        corners = corners + (x, y)
        paper = [x - 0.5, y - 0.5, n, n]
    else:
        src = np.array([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]], np.float32)
        H = cv2.getPerspectiveTransform(src, np.asarray(dst_quad, np.float32))
        h, w = img.shape[:2]
        warped = cv2.warpPerspective(patch, H, (w, h), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpPerspective(np.ones_like(patch), H, (w, h), flags=cv2.INTER_LINEAR)
        img[:] = img * (1.0 - alpha[..., None]) + warped[..., None]
        corners = cv2.perspectiveTransform(corners.reshape(1, 4, 2), H).reshape(4, 2)
        q = np.asarray(dst_quad, np.float64)
        paper = [q[:, 0].min(), q[:, 1].min(), np.ptp(q[:, 0]), np.ptp(q[:, 1])]

    edges = np.hypot(*(np.roll(corners, -1, axis=0) - corners).T)  # top right bottom left
    return {
        "id": MARKER_ID,
        "dictionary": "DICT_4X4_50",
        "side_px": float(side_px),
        "marker_mm": MARKER_MM,
        "corners": corners.round(3).tolist(),
        "edge_lengths_px": edges.round(3).tolist(),
        "paper_bbox": [round(float(v), 3) for v in paper],
    }


# --------------------------------------------------------------------------- cases

SCALE_300 = MARKER_MM / 300.0


def _ok_expect(**kw):
    exp = {"quality_verdict": "ok", "marker_found": True, "tilted": False, "too_far": False}
    exp.update(kw)
    return exp


# name -> spec. Each spec lists cracks as (points, widths); mm_per_px follows the marker
# (a bigger marker in the frame means the camera is closer).
CASES = {
    "widths": dict(
        description="Four horizontal cracks 3, 6, 10, 20 px wide, 900 px long; marker 300 px.",
        cracks=[(hline(100, 1000, 200, 3), 3), (hline(100, 1000, 450, 6), 6),
                (hline(100, 1000, 700, 10), 10), (hline(100, 1000, 950, 20), 20)],
        marker=dict(side=300, top_left=(1100, 450)),
    ),
    "angled": dict(
        description="Straight cracks at 30, 45, 60 and 135 degrees (tests diagonal length steps).",
        cracks=[(angled_line(300, 300, 30, 380), 6), (angled_line(750, 300, 45, 380), 4),
                (angled_line(300, 850, 60, 380), 10), (angled_line(750, 850, 135, 380), 3)],
        marker=dict(side=300, top_left=(1150, 450)),
    ),
    "meander": dict(
        description="A winding 5 px crack and a crack tapering 12 -> 3 px; marker 300 px.",
        cracks=[([(80, 150), (250, 260), (420, 230), (600, 380), (760, 350), (980, 520)], 5),
                ([(100, 700), (350, 780), (600, 900), (850, 1000), (1050, 1120)], [12, 9, 6, 3])],
        marker=dict(side=300, top_left=(1150, 150)),
    ),
    "hairline": dict(
        description="A 2 px crack: below the 3 px resolution guard, agent should ask for a closer photo.",
        cracks=[(hline(100, 1000, 600, 2), 2)],
        marker=dict(side=300, top_left=(1150, 450)),
    ),
    **{
        f"marker_{side:03d}": dict(
            description=f"Marker {side} px (camera distance proxy) with one 6 px crack.",
            cracks=[(hline(100, 900, 600, 6), 6)],
            marker=dict(side=side, top_left=(1580 - _paper_px(side), 600 - _paper_px(side) // 2)),
            expect=dict(too_far=side < 80),
        )
        for side in (60, 120, 210, 300, 450)
    },
    "tilted": dict(
        description="Marker seen at a steep angle (top edge ~70% of bottom edge); expect tilted=True.",
        cracks=[(hline(100, 900, 600, 6), 6)],
        marker=dict(side=300, quad=[(1170, 420), (1470, 420), (1550, 820), (1090, 820)]),
        expect=dict(tilted=True),
    ),
    "no_marker": dict(
        description="Cracks but no scale marker: no mm values may be reported.",
        cracks=[(hline(100, 1400, 400, 6), 6), (angled_line(800, 850, 20, 900), 10)],
        marker=None,
        expect=dict(marker_found=False),
    ),
    "no_crack": dict(
        description="Clean surface with a marker and no crack.",
        cracks=[],
        marker=dict(side=300, top_left=(1150, 450)),
    ),
    "stain": dict(
        description="Dark blotchy stain and no crack (false-positive check).",
        cracks=[],
        marker=dict(side=300, top_left=(1150, 450)),
        stain=True,
    ),
}

# Photometric variants of "widths": same geometry and mask, degraded image.
VARIANTS = {
    "blurry": ("widths", "Gaussian blur sigma 4 (out of focus).", "blurry"),
    "dark": ("widths", "Brightness x0.15 (underexposed).", "dark"),
    "overexposed": ("widths", "Brightness x0.6 + 160 (washed out).", "overexposed"),
    "glare": ("widths", "Saturated specular hotspot over ~8% of the image.", "glare"),
}


def _seed_for(name: str) -> int:
    return SEED + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def _add_stain(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    blob = np.zeros((h, w), np.float32)
    for _ in range(14):
        c = (int(rng.uniform(250, 750)), int(rng.uniform(350, 850)))
        axes = (int(rng.uniform(40, 140)), int(rng.uniform(30, 110)))
        cv2.ellipse(blob, c, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    blob = cv2.GaussianBlur(blob, (0, 0), 25)
    blob = np.clip(blob / max(blob.max(), 1e-6), 0, 1) * 0.45
    img[:] = img * (1.0 - blob[..., None])


def _degrade(img: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    f = img.astype(np.float32)
    if kind == "blurry":
        return cv2.GaussianBlur(f, (0, 0), 4.0)
    if kind == "dark":
        return f * 0.15
    if kind == "overexposed":
        return f * 0.6 + 160.0
    if kind == "glare":
        h, w = f.shape[:2]
        spot = np.zeros((h, w), np.float32)
        cv2.ellipse(spot, (520, 560), (300, 220), 15, 0, 360, 1.0, -1)
        spot = cv2.GaussianBlur(spot, (0, 0), 12)
        return f * (1.0 - spot[..., None]) + 255.0 * spot[..., None]
    raise ValueError(kind)


def _build_base(name: str, spec: dict):
    rng = np.random.default_rng(_seed_for(name))
    img = concrete_texture(rng)
    h, w = img.shape[:2]

    mk = spec.get("marker")
    marker = None
    if mk is not None:
        marker = paste_marker(img, mk["side"], mk.get("top_left"), mk.get("quad"))
    mm_per_px = MARKER_MM / mk["side"] if mk else SCALE_300

    if spec.get("stain"):
        _add_stain(img, rng)

    labels = np.zeros((h, w), np.uint8)
    cracks = []
    for i, (pts, widths) in enumerate(spec["cracks"], start=1):
        cov = crack_coverage((h, w), pts, widths)
        img[:] = img * (1.0 - cov[..., None]) + CRACK_GRAY * cov[..., None]
        labels[cov > 0.5] = i
        cracks.append(crack_truth(i, pts, widths, mm_per_px))

    img = img + rng.normal(0.0, 2.0, img.shape).astype(np.float32)  # sensor noise
    meta = {
        "name": name,
        "description": spec["description"],
        "size": [w, h],
        "mm_per_px": round(mm_per_px, 8),
        "marker": marker,
        "cracks": cracks,
        "expected": _ok_expect(**spec.get("expect", {})),
    }
    return img, labels, meta


def build_case(name: str):
    """Return (bgr uint8 image, labels uint8, metadata dict) for one case."""
    img, labels, meta = _build(name)
    return img.copy(), labels.copy(), json.loads(json.dumps(meta))


@lru_cache(maxsize=None)
def _build(name: str):
    if name in VARIANTS:
        base, desc, kind = VARIANTS[name]
        img, labels, meta = _build_base(base, CASES[base])
        img = _degrade(img, kind, np.random.default_rng(_seed_for(name)))
        meta = {**meta, "name": name, "description": f"{desc} Geometry of '{base}'.",
                "variant_of": base, "expected": {**meta["expected"], "quality_verdict": kind}}
    else:
        img, labels, meta = _build_base(name, CASES[name])
    img = _to_uint8(img)
    meta["image_sha256"] = hashlib.sha256(img.tobytes()).hexdigest()
    return img, labels, meta


def case_names():
    return list(CASES) + list(VARIANTS)


def write_all(out_dir: Path = DEFAULT_OUT) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for name in case_names():
        img, labels, meta = build_case(name)
        cv2.imwrite(str(out_dir / f"{name}.png"), img)
        cv2.imwrite(str(out_dir / f"{name}_mask.png"), np.where(labels > 0, 255, 0).astype(np.uint8))
        cv2.imwrite(str(out_dir / f"{name}_labels.png"), labels)
        meta = {**meta, "image": f"{name}.png", "mask": f"{name}_mask.png", "labels": f"{name}_labels.png"}
        (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        index.append(name)
    (out_dir / "index.json").write_text(
        json.dumps({"seed": SEED, "opencv": cv2.__version__, "cases": index}, indent=2), encoding="utf-8")
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    names = write_all(args.out)
    print(f"Wrote {len(names)} cases to {args.out}")
    for n in names:
        _, _, m = build_case(n)
        widths = ", ".join(f"{c['max_width_px']:g}px={c['max_width_mm']:.3f}mm" for c in m["cracks"]) or "no cracks"
        print(f"  {n:<12} mm/px={m['mm_per_px']:.5f}  {widths}")


if __name__ == "__main__":
    main()
