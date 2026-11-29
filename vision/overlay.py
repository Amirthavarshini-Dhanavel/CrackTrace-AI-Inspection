"""Result image for people: crack mask in red, centerline in blue, marker in green, labels.

Drawn on a display copy (longest side `max_side`, default 2048 px), because a 50 MP JPEG
is too heavy for a web page. The mask is downscaled with INTER_AREA and its coverage is
boosted, so a 2 px hairline on the full photo still shows up as a red line.
"""

from __future__ import annotations

import cv2
import numpy as np

from vision.io import to_working, working_copy

RED = (40, 40, 230)
BLUE = (230, 120, 20)
GREEN = (60, 200, 60)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
MASK_ALPHA = 0.55
DISPLAY_MAX_SIDE = 2048


def _label(img, text, org, scale, colour=WHITE, bg=BLACK):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x = int(np.clip(org[0], 0, max(img.shape[1] - tw - 4, 0)))
    y = int(np.clip(org[1], th + 4, img.shape[0] - base - 2))
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + base + 1), bg, -1)
    cv2.putText(img, text, (x, y), font, scale, colour, thick, cv2.LINE_AA)


def crack_label(m: dict) -> str:
    """Short label: '#2  max 0.62 mm  L 148 mm' (px when there is no scale)."""
    if m.get("max_width_mm") is not None:
        text = f"#{m['crack_id']}  max {m['max_width_mm']:.2f} mm  L {m['length_mm']:.0f} mm"
    else:
        text = f"#{m['crack_id']}  max {m['max_width_px']:.1f} px  L {m['length_px']:.0f} px (no scale)"
    return text + ("  (too thin: retake closer)" if m.get("too_thin_for_photo") else "")


def draw_overlay(img: np.ndarray, labels: np.ndarray | None = None, skeleton: np.ndarray | None = None,
                 marker: dict | None = None, measurements=None, title: str | None = None,
                 max_side: int = DISPLAY_MAX_SIDE) -> np.ndarray:
    """Overlay image (BGR, longest side <= max_side). All inputs are full-resolution."""
    out, scale = working_copy(img, max_side)
    h, w = out.shape[:2]
    text_scale = max(0.45, w / 2400)

    if labels is not None and np.any(labels):
        cover = cv2.resize((np.asarray(labels) > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        alpha = np.clip(cover / max(scale, 1e-6), 0, 1)[..., None] * MASK_ALPHA
        out = (out * (1 - alpha) + np.array(RED, np.float32) * alpha).astype(np.uint8)
    if skeleton is not None and np.any(skeleton):
        sk = cv2.resize(np.asarray(skeleton, np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0
        out[sk] = BLUE

    if marker and marker.get("found"):
        quad = to_working(marker["corners"], scale)
        cv2.polylines(out, [np.round(quad).astype(np.int32)], True, GREEN, max(2, int(round(w / 800))), cv2.LINE_AA)
        x, y = quad.min(axis=0)
        _label(out, f"marker {marker['marker_mm']:g} mm = {marker['side_px']:.0f} px", (x, y - 6), text_scale * 0.8,
               BLACK, GREEN)

    for m in measurements or []:
        bx, by, bw, bh = m["bbox"]
        (x0, y0), (x1, y1) = to_working([[bx, by], [bx + bw, by + bh]], scale)
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), WHITE, 1, cv2.LINE_AA)
        _label(out, crack_label(m), (x0, y0 - 6), text_scale)

    if title:
        _label(out, title, (8, 8 + int(30 * text_scale)), text_scale * 1.1)
    return out


def main(argv=None):
    """Draw an overlay from a photo and its mask: `python -m vision.overlay photo.jpg mask.png`."""
    import argparse
    from pathlib import Path

    from vision.io import load_image, save_image
    from vision.marker import find_scale_marker
    from vision.measure import measure_cracks

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("mask", type=Path)
    args = ap.parse_args(argv)
    img = load_image(args.image)
    mask = cv2.cvtColor(load_image(args.mask), cv2.COLOR_BGR2GRAY)
    _, labels = cv2.connectedComponents((mask > 127).astype(np.uint8), connectivity=8)
    marker = find_scale_marker(img)
    results, skeleton = measure_cracks(labels, marker["mm_per_px"])
    out = draw_overlay(img, labels, skeleton, marker, results)
    print(f"saved {save_image(Path('outputs') / f'{args.image.stem}_overlay.jpg', out)}")


if __name__ == "__main__":
    main()
