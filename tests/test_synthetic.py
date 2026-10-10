"""The golden images must be exactly what their JSON says, or every later test is meaningless."""

import json

import cv2
import numpy as np
import pytest

from tests import make_synthetic as ms

MARKER_CASES = [n for n in ms.case_names() if ms.build_case(n)[2]["marker"]]


def detect_marker(img):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ms.MARKER_DICT), params)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    hits = [c.reshape(4, 2) for c, i in zip(corners, ids.ravel()) if i == ms.MARKER_ID]
    return hits[0] if hits else None


def test_generation_is_deterministic():
    a, la, ma = ms._build_base("widths", ms.CASES["widths"])
    b, lb, mb = ms._build_base("widths", ms.CASES["widths"])
    assert np.array_equal(a, b) and np.array_equal(la, lb) and ma == mb


@pytest.mark.parametrize("name", ms.case_names())
def test_case_is_well_formed(golden, name):
    img, labels, meta = golden(name)
    w, h = meta["size"]
    assert img.shape == (h, w, 3) and img.dtype == np.uint8
    assert labels.shape == (h, w)
    assert sorted(set(np.unique(labels)) - {0}) == [c["id"] for c in meta["cracks"]]
    for c in meta["cracks"]:
        assert c["max_width_mm"] == pytest.approx(c["max_width_px"] * meta["mm_per_px"], abs=1e-3)
        assert c["length_mm"] == pytest.approx(c["length_px"] * meta["mm_per_px"], abs=1e-2)
        assert c["too_thin_for_photo"] == (c["max_width_px"] < 3)


@pytest.mark.parametrize("name", ms.case_names())
def test_each_crack_is_one_connected_component(golden, name):
    _, labels, meta = golden(name)
    for c in meta["cracks"]:
        n, _ = cv2.connectedComponents((labels == c["id"]).astype(np.uint8), connectivity=8)
        assert n - 1 == 1, f"crack {c['id']} split into {n - 1} pieces"


def test_horizontal_cracks_have_exact_pixel_width(golden):
    _, labels, meta = golden("widths")
    for c in meta["cracks"]:
        x_mid = int(np.mean([p[0] for p in c["points"]]))
        assert int((labels[:, x_mid] == c["id"]).sum()) == c["max_width_px"]


@pytest.mark.parametrize("name", ["widths", "angled", "hairline", "marker_300", "no_marker"])
def test_constant_width_cracks_have_true_mean_width(golden, name):
    """Area / centreline length equals the drawn width within 1 px at any angle."""
    _, labels, meta = golden(name)
    for c in meta["cracks"]:
        width = (labels == c["id"]).sum() / c["length_px"]
        assert abs(width - c["max_width_px"]) <= 1.0, f"crack {c['id']}: {width:.2f} px"
        assert abs(width - c["max_width_px"]) <= 0.7


def test_tapered_crack_widths_follow_segments(golden):
    _, labels, meta = golden("meander")
    taper = meta["cracks"][1]
    pts = np.asarray(taper["points"])
    for (a, b), w in zip(zip(pts[:-1], pts[1:]), taper["segment_widths_px"]):
        mid = ((a + b) / 2).round().astype(int)
        d = b - a
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        across = [tuple((mid + n * t).round().astype(int)) for t in np.arange(-15, 15.01, 0.25)]
        inside = sum(labels[y, x] == taper["id"] for x, y in across) * 0.25
        assert abs(inside - w) <= 1.0


@pytest.mark.parametrize("name", MARKER_CASES)
def test_marker_is_detectable_at_the_stated_corners(golden, name):
    img, _, meta = golden(name)
    found = detect_marker(img)
    assert found is not None, "marker not detected"
    err = np.abs(found - np.asarray(meta["marker"]["corners"])).max()
    tolerance = 2.0 if meta["expected"]["quality_verdict"] == "blurry" else 0.3
    assert err <= tolerance, f"corner error {err:.2f} px"


@pytest.mark.parametrize("name", ["widths", "marker_060", "marker_120", "marker_210", "marker_450"])
def test_marker_side_gives_known_scale(golden, name):
    img, _, meta = golden(name)
    corners = detect_marker(img)
    side = np.hypot(*(np.roll(corners, -1, axis=0) - corners).T).mean()
    assert abs(side - meta["marker"]["side_px"]) <= 1.0
    assert ms.MARKER_MM / side == pytest.approx(meta["mm_per_px"], rel=0.01)
    assert meta["expected"]["too_far"] == (meta["marker"]["side_px"] < 80)


def test_tilted_marker_has_unequal_opposite_edges(golden):
    _, _, meta = golden("tilted")
    top, right, bottom, left = meta["marker"]["edge_lengths_px"]
    assert max(top, bottom) / min(top, bottom) > 1.10
    assert meta["expected"]["tilted"] is True


def test_no_marker_case_has_no_marker(golden):
    img, _, meta = golden("no_marker")
    assert meta["marker"] is None and detect_marker(img) is None


@pytest.mark.parametrize("name", MARKER_CASES)
def test_cracks_never_touch_the_marker_paper(golden, name):
    _, labels, meta = golden(name)
    x, y, w, h = meta["marker"]["paper_bbox"]
    roi = labels[max(int(y) - 2, 0):int(y + h) + 3, max(int(x) - 2, 0):int(x + w) + 3]
    assert not roi.any()


def test_quality_variants_are_actually_degraded(golden):
    def stats(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
        return dict(blur=cv2.Laplacian(gray, cv2.CV_64F).var(), mean=gray.mean(),
                    bright=(gray > 245).mean(), glare=(v > 250).mean())

    ok, blurry, dark, over, glare = (stats(golden(n)[0]) for n in ("widths", "blurry", "dark", "overexposed", "glare"))
    assert blurry["blur"] < ok["blur"] / 10
    assert dark["mean"] < 40 < ok["mean"]
    assert over["bright"] > 0.5 > ok["bright"]
    assert glare["glare"] > 0.03 > ok["glare"]


def test_write_all_round_trips(tmp_path):
    names = ms.write_all(tmp_path)
    assert json.loads((tmp_path / "index.json").read_text())["cases"] == names
    img, labels, meta = ms.build_case("widths")
    assert np.array_equal(cv2.imread(str(tmp_path / "widths.png")), img)
    assert np.array_equal(cv2.imread(str(tmp_path / "widths_labels.png"), cv2.IMREAD_UNCHANGED), labels)
    saved = json.loads((tmp_path / "widths.json").read_text())
    assert saved["cracks"] == meta["cracks"] and saved["image_sha256"] == meta["image_sha256"]
