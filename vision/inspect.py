"""Run the whole vision pipeline on one photo (or video): `python -m vision.inspect photo.jpg`.

Order: anonymize -> find_scale_marker -> assess_quality (marker card left out) ->
detect_cracks (marker hidden) -> measure_crack -> overlay [-> compare_with_previous].
Saves `<name>_overlay.jpg`, `<name>_mask.png` and `<name>_inspection.json` to the output
folder and prints a summary.

This makes no decisions: it reports measurements and `issues` (problems found by the
tools). Choosing the next step (recapture, zoom, approval) is the agent's job (Step 4).
Millimetres are reported only with a marker that is found and not tilted.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from vision.compare import compare_with_previous
from vision.io import VIDEO_SUFFIXES, load_image, save_image
from vision.marker import find_scale_marker, marker_visible
from vision.measure import measure_cracks
from vision.overlay import draw_overlay
from vision.privacy import anonymize
from vision.quality import assess_quality, best_frame_from_video
from vision.segment import detect_cracks

LOW_CONFIDENCE = 0.6


def inspect_image(img: np.ndarray, marker_mm: float | None = None, previous: np.ndarray | None = None,
                  blur_faces: bool = True) -> tuple[dict, dict]:
    """Full pipeline on a full-resolution BGR image.

    Returns `(report, images)`: report is JSON-ready; images = {overlay, labels, skeleton,
    image (anonymized), comparison (or None)}.
    """
    timings = {}

    def timed(name, fn, *a, **kw):
        t = time.perf_counter()
        out = fn(*a, **kw)
        timings[name] = round((time.perf_counter() - t) * 1000, 1)
        return out

    privacy = {"checked": False, "faces": 0, "note": "skipped"}
    if blur_faces:
        privacy, img = timed("anonymize", anonymize, img)
    marker = timed("find_scale_marker", find_scale_marker, img, marker_mm)
    ignore = [marker["paper_bbox"]] if marker["found"] else None
    quality = timed("assess_quality", assess_quality, img, ignore_boxes=ignore)
    detection, labels = timed("detect_cracks", detect_cracks, img, marker)

    scale_ok = marker["found"] and not marker["tilted"]
    mm_per_px = marker["mm_per_px"] if scale_ok else None
    measurements, skeleton = timed("measure_crack", measure_cracks, labels, mm_per_px, detection["cracks"])
    for m, c in zip(measurements, detection["cracks"]):
        m["confidence"] = c["confidence"]

    issues = []
    if quality["verdict"] != "ok":
        issues.append({"tool": "assess_quality", "problem": quality["verdict"], "hint": quality["hint"]})
    if marker["verdict"] != "ok":
        issues.append({"tool": "find_scale_marker", "problem": marker["verdict"], "hint": marker["hint"]})
    if not scale_ok:
        issues.append({"tool": "measure_crack", "problem": "no_scale",
                       "hint": "Millimetres not reported: needs a marker that is visible and not tilted."})
    for m in measurements:
        if m["too_thin_for_photo"]:
            issues.append({"tool": "measure_crack", "problem": "too_thin", "crack_id": m["crack_id"],
                           "hint": "Crack is under 3 px wide in this photo: retake closer for a reliable width."})
        if m["confidence"] < LOW_CONFIDENCE:
            issues.append({"tool": "detect_cracks", "problem": "low_confidence", "crack_id": m["crack_id"],
                           "hint": "Unsure detection: enhance the region and detect again."})

    comparison, comp_img = None, None
    if previous is not None:
        prev_marker = find_scale_marker(previous, marker_mm)
        _, prev_labels = detect_cracks(previous, prev_marker)
        comparison, comp_img = timed("compare_with_previous", compare_with_previous,
                                     previous, prev_labels, img, labels, mm_per_px)
        if not comparison["aligned"]:
            issues.append({"tool": "compare_with_previous", "problem": "not_aligned",
                           "hint": "Could not align with the previous photo: take it from a similar position."})

    widths = [m["max_width_mm"] for m in measurements if m["max_width_mm"] is not None]
    title = (f"{len(measurements)} crack(s)" + (f", widest {max(widths):.2f} mm" if widths else "")
             + (f"  |  {marker['mm_per_px']:.4f} mm/px" if scale_ok else "  |  no scale"))
    overlay = timed("overlay", draw_overlay, img, labels, skeleton, marker, measurements, title)

    h, w = img.shape[:2]
    report = {
        "image_size": [w, h],
        "opencv_version": cv2.__version__,
        "privacy": privacy,
        "quality": quality,
        "marker": marker,
        "detection": {k: v for k, v in detection.items() if k != "cracks"},
        "cracks": measurements,
        "max_width_mm": max(widths) if widths else None,
        "scale_known": scale_ok,
        "comparison": comparison,
        "issues": issues,
        "timings_ms": timings,
    }
    return report, {"overlay": overlay, "labels": labels, "skeleton": skeleton, "image": img,
                    "comparison": comp_img}


def inspect_file(path, out_dir="outputs", marker_mm=None, previous=None, blur_faces=True) -> dict:
    """`inspect_image` on a photo or video file; writes overlay, mask and JSON to `out_dir`."""
    path, out_dir = Path(path), Path(out_dir)
    source = {"file": path.name}
    if path.suffix.lower() in VIDEO_SUFFIXES:
        frame_info, img = best_frame_from_video(path, accept=marker_visible)
        source.update({"type": "video", "frame_index": frame_info["frame_index"], "time_s": frame_info["time_s"],
                       "marker_in_frame": frame_info["accepted"], "sharp_frames": frame_info["sharp_frames"],
                       "frames_scored": frame_info["frames_scored"]})
    else:
        img = load_image(path)
        source["type"] = "photo"
    prev_img = load_image(previous) if previous else None
    report, images = inspect_image(img, marker_mm, prev_img, blur_faces)
    report = {"source": source, **report}

    stem = out_dir / path.stem
    files = {
        "overlay": str(save_image(f"{stem}_overlay.jpg", images["overlay"], jpeg_quality=90)),
        "mask": str(save_image(f"{stem}_mask.png", np.where(images["labels"] > 0, 255, 0).astype(np.uint8))),
    }
    if images["comparison"] is not None:
        files["comparison"] = str(save_image(f"{stem}_comparison.jpg", images["comparison"], jpeg_quality=90))
    report["files"] = files
    json_path = Path(f"{stem}_inspection.json")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["files"]["json"] = str(json_path)
    return report


def summary(report: dict) -> str:
    q, m = report["quality"], report["marker"]
    lines = [f"{report['source']['file']}: {report['image_size'][0]}x{report['image_size'][1]}, "
             f"quality {q['verdict']} (blur effect {q['blur_effect']:.2f}), faces blurred {report['privacy']['faces']}"]
    if m["found"]:
        lines.append(f"  marker: {m['verdict']}, side {m['side_px']:.1f} px -> {m['mm_per_px']:.4f} mm/px ({m['size_rating']})")
    else:
        lines.append("  marker: not found -> no millimetres")
    lines.append(f"  cracks: {len(report['cracks'])} ({report['detection']['detector']} detector)")
    for c in report["cracks"]:
        if c["max_width_mm"] is not None:
            size = f"max width {c['max_width_mm']:.2f} mm, mean {c['mean_width_mm']:.2f} mm, length {c['length_mm']:.0f} mm"
        else:
            size = f"max width {c['max_width_px']:.1f} px, length {c['length_px']:.0f} px"
        lines.append(f"    #{c['crack_id']}: {size}, confidence {c['confidence']:.2f}"
                     + (", TOO THIN" if c["too_thin_for_photo"] else ""))
    if report["comparison"]:
        cmp = report["comparison"]
        if cmp["aligned"]:
            change = cmp["width_change_mm"] if cmp["width_change_mm"] is not None else cmp["width_change_px"]
            unit = "mm" if cmp["width_change_mm"] is not None else "px"
            lines.append(f"  vs previous: aligned ({cmp['inliers']} inliers), width change {change:+.3f} {unit} "
                         f"({cmp['growth_pct']}%, " + ("significant" if cmp["growth_significant"] else
                                                     f"within the {cmp['width_noise_px']:.1f} px noise floor") + ")")
        else:
            lines.append(f"  vs previous: NOT aligned ({cmp['reason']})")
    for i in report["issues"]:
        lines.append(f"  issue [{i['tool']}] {i['problem']}: {i['hint']}")
    lines.append("  timings ms: " + ", ".join(f"{k} {v:.0f}" for k, v in report["timings_ms"].items()))
    lines.append("  saved: " + ", ".join(report["files"].values()))
    return "\n".join(lines)


def main(argv=None):
    """`python -m vision.inspect photo.jpg [--previous old.jpg] [--marker-mm 49.6] [--out outputs]`."""
    import argparse

    from dotenv import load_dotenv

    from vision.io import ImageLoadError, VideoLoadError

    load_dotenv()   # MARKER_MM from .env

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path, help="photos or videos")
    ap.add_argument("--previous", type=Path, help="earlier photo of the same crack, for growth")
    ap.add_argument("--marker-mm", type=float, help="measured side of the printed marker (default: MARKER_MM or 50)")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--no-anonymize", action="store_true", help="skip face blurring")
    args = ap.parse_args(argv)
    for f in args.files:
        try:
            report = inspect_file(f, args.out, args.marker_mm, args.previous, not args.no_anonymize)
        except (ImageLoadError, VideoLoadError) as e:
            print(f"ERROR {e}")
            continue
        print(summary(report))


if __name__ == "__main__":
    main()
