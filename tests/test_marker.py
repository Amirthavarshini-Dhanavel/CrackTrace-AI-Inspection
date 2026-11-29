import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests import make_synthetic as ms
from vision.io import load_image
from vision.marker import (TOO_FAR_PX, find_scale_marker, marker_geometry, marker_mm_from_env, marker_visible,
                           paper_quad, rectify)

DATA = Path(__file__).resolve().parents[1] / "data"
WITH_MARKER = [n for n in ms.case_names() if n != "no_marker"]


@pytest.mark.parametrize("name", WITH_MARKER)
def test_golden_scale_and_flags(golden, name):
    img, _, meta = golden(name)
    r = find_scale_marker(img, marker_mm=ms.MARKER_MM)
    exp = meta["expected"]
    assert r["found"]
    assert r["tilted"] == exp["tilted"] and r["too_far"] == exp["too_far"]
    if not exp["tilted"]:
        # scale error ~ corner error / side: 0.3 px of corner error on sharp images, 3 px blurred
        tol = (3.0 if name == "blurry" else 0.3) / meta["marker"]["side_px"]
        assert r["mm_per_px"] == pytest.approx(meta["mm_per_px"], rel=tol)
    expected_verdict = "tilted" if exp["tilted"] else "too_far" if exp["too_far"] else "ok"
    assert r["verdict"] == expected_verdict
    json.dumps(r)


@pytest.mark.parametrize("name", ["widths", "marker_060", "marker_450", "tilted", "dark"])
def test_corners_match_ground_truth(golden, name):
    img, _, meta = golden(name)
    r = find_scale_marker(img)
    err = np.abs(np.array(r["corners"]) - np.array(meta["marker"]["corners"])).max()
    assert err < 0.25


def test_no_marker_reports_no_scale(golden):
    img, _, _ = golden("no_marker")
    r = find_scale_marker(img)
    assert not r["found"] and r["verdict"] == "not_found"
    assert r["mm_per_px"] is None and r["side_px"] is None and r["corners"] is None
    assert "place the printed marker" in r["hint"]


def test_too_far_threshold(golden):
    r = find_scale_marker(golden("marker_060")[0])
    assert r["side_px"] < TOO_FAR_PX and r["size_rating"] == "too_far"
    assert find_scale_marker(golden("marker_120")[0])["size_rating"] == "small"
    assert find_scale_marker(golden("marker_210")[0])["size_rating"] == "good"
    assert find_scale_marker(golden("marker_450")[0])["size_rating"] == "excellent"


def test_marker_mm_sets_the_scale(golden, monkeypatch):
    img, _, meta = golden("widths")
    side = meta["marker"]["side_px"]
    assert find_scale_marker(img, marker_mm=49.6)["mm_per_px"] == pytest.approx(49.6 / side, rel=1e-3)
    monkeypatch.setenv("MARKER_MM", "48.0")
    assert marker_mm_from_env() == 48.0
    assert find_scale_marker(img)["mm_per_px"] == pytest.approx(48.0 / side, rel=1e-3)
    monkeypatch.setenv("MARKER_MM", "")
    assert marker_mm_from_env() == 50.0


@pytest.mark.parametrize("angle", [30, 90])
def test_in_plane_rotation_is_not_tilt(golden, angle):
    """Turning the phone (not tilting it) keeps the scale and must not be flagged."""
    img, _, meta = golden("widths")
    h, w = img.shape[:2]
    if angle == 90:
        rotated = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)   # portrait photo of the same wall
    else:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    r = find_scale_marker(rotated)
    assert r["found"] and not r["tilted"]
    assert r["mm_per_px"] == pytest.approx(meta["mm_per_px"], rel=0.005)


def test_geometry_of_a_trapezoid():
    g = marker_geometry([[10, 0], [90, 0], [100, 100], [0, 100]])
    assert g["edge_ratio"] == pytest.approx(0.2, abs=1e-9)
    assert g["max_angle_error_deg"] > 5


def test_paper_box_covers_the_printed_card(golden):
    img, _, meta = golden("widths")
    r = find_scale_marker(img)
    x, y, w, h = r["paper_bbox"]
    px, py, pw, ph = meta["marker"]["paper_bbox"]
    assert x <= px + 1 and y <= py + 1 and x + w >= px + pw - 1 and y + h >= py + ph - 1
    q = paper_quad(r["corners"], margin=0)
    assert np.allclose(q, r["corners"], atol=1e-3)


def test_marker_visible(golden):
    assert marker_visible(golden("widths")[0])
    assert not marker_visible(golden("no_marker")[0])


def test_wrong_marker_id_is_reported():
    img = np.full((600, 800, 3), 150, np.uint8)
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 5, 180)
    img[200:380, 300:480] = m[..., None]
    img[180:200, 280:500] = img[380:400, 280:500] = 255
    img[180:400, 280:300] = img[180:400, 480:500] = 255
    r = find_scale_marker(img)
    assert not r["found"] and r["other_ids"] == [5] and "id [5]" in r["hint"]


def test_rectify_makes_the_tilted_marker_square(golden):
    img, labels, meta = golden("tilted")
    r = find_scale_marker(img)
    flat, H, info = rectify(img, r)
    again = find_scale_marker(flat)
    assert again["found"] and again["edge_ratio"] < 0.02 and not again["tilted"]
    assert again["side_px"] == pytest.approx(r["side_px"], rel=0.02)
    mapped = cv2.perspectiveTransform(np.array(r["corners"], np.float64).reshape(1, 4, 2), H).reshape(4, 2)
    assert np.abs(mapped - np.array(again["corners"])).max() < 1.0


def test_own_photo_marker():
    path = DATA / "20261009_184519.jpg"
    if not path.is_file():
        pytest.skip("own photo not present")
    r = find_scale_marker(load_image(path))
    assert r["found"] and r["verdict"] == "ok"
    assert 150 < r["side_px"] < 300 and r["edge_ratio"] < 0.02
