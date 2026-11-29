import json

import cv2
import numpy as np
import pytest

from vision.inspect import inspect_file, inspect_image, summary
from vision.io import save_image
from vision.marker import find_scale_marker
from vision.measure import measure_cracks
from vision.overlay import crack_label, draw_overlay
from vision.segment import detect_cracks


def test_overlay_draws_mask_centerline_marker_and_labels(golden):
    img, labels, meta = golden("widths")
    marker = find_scale_marker(img)
    results, skeleton = measure_cracks(labels, marker["mm_per_px"])
    out = draw_overlay(img, labels, skeleton, marker, results, title="test")
    assert out.shape == img.shape and out.dtype == np.uint8
    b, g, r = (out[..., i].astype(int) for i in range(3))
    crack = labels > 0
    assert ((r - g)[crack] > 30).mean() > 0.5           # red tint on the cracks
    assert ((b > 200) & (g < 150) & (r < 60)).sum() > 1000   # blue centerlines
    assert ((g > 180) & (r < 100) & (b < 100)).sum() > 500   # green marker outline
    assert not np.array_equal(out, img)


def test_overlay_is_downscaled_for_display(golden):
    img, labels, _ = golden("hairline")
    big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    big_labels = cv2.resize(labels, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    out = draw_overlay(big, big_labels)
    assert max(out.shape[:2]) == 2048
    assert ((out[..., 2].astype(int) - out[..., 1]) > 30).sum() > 500   # 6 px line still visible at 0.43x


def test_crack_label_units():
    m = {"crack_id": 2, "max_width_mm": 0.623, "length_mm": 148.2, "max_width_px": 3.7, "length_px": 890,
         "too_thin_for_photo": False}
    assert crack_label(m) == "#2  max 0.62 mm  L 148 mm"
    m.update(max_width_mm=None, length_mm=None)
    assert "px" in crack_label(m) and "no scale" in crack_label(m)


def test_inspect_widths_reports_true_millimetres(golden):
    img, _, meta = golden("widths")
    report, images = inspect_image(img, marker_mm=50.0, blur_faces=False)
    assert report["quality"]["verdict"] == "ok" and report["marker"]["verdict"] == "ok"
    assert report["scale_known"] and report["issues"] == []
    assert len(report["cracks"]) == 4
    found = sorted(c["max_width_mm"] for c in report["cracks"])
    truth = sorted(c["max_width_mm"] for c in meta["cracks"])
    assert np.allclose(found, truth, atol=meta["mm_per_px"] + 1e-6)
    assert report["max_width_mm"] == pytest.approx(max(truth), abs=meta["mm_per_px"])
    assert set(report["timings_ms"]) >= {"find_scale_marker", "assess_quality", "detect_cracks", "measure_crack"}
    json.dumps(report)
    assert images["overlay"].shape == img.shape


@pytest.mark.parametrize("name, problem", [("no_marker", "not_found"), ("tilted", "tilted"),
                                           ("marker_060", "too_far"), ("blurry", "blurry"),
                                           ("hairline", "too_thin")])
def test_inspect_lists_the_issue(golden, name, problem):
    img, _, _ = golden(name)
    report, _ = inspect_image(img, blur_faces=False)
    assert problem in {i["problem"] for i in report["issues"]}


@pytest.mark.parametrize("name", ["no_marker", "tilted"])
def test_no_millimetres_without_a_usable_marker(golden, name):
    img, _, _ = golden(name)
    report, _ = inspect_image(img, blur_faces=False)
    assert not report["scale_known"] and report["max_width_mm"] is None
    assert report["cracks"] and all(c["max_width_mm"] is None for c in report["cracks"])
    assert "no_scale" in {i["problem"] for i in report["issues"]}


def test_inspect_clean_surface(golden):
    report, _ = inspect_image(golden("no_crack")[0], blur_faces=False)
    assert report["cracks"] == [] and report["max_width_mm"] is None and report["issues"] == []


def test_inspect_file_writes_outputs(golden, tmp_path):
    img, _, _ = golden("meander")
    photo = save_image(tmp_path / "meander.png", img)
    previous = save_image(tmp_path / "meander_before.png", img)
    report = inspect_file(photo, tmp_path / "out", previous=previous, blur_faces=False)
    for key in ("overlay", "mask", "json", "comparison"):
        assert (tmp_path / "out").joinpath(report["files"][key].split("\\")[-1].split("/")[-1]).is_file()
    assert report["comparison"]["aligned"] and abs(report["comparison"]["width_change_px"]) < 0.5
    saved = json.loads((tmp_path / "out" / "meander_inspection.json").read_text(encoding="utf-8"))
    assert saved["source"] == {"file": "meander.png", "type": "photo"}
    text = summary(report)
    assert "marker: ok" in text and "#1" in text and "vs previous: aligned" in text
