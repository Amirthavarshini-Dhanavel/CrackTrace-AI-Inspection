import json

import cv2
import numpy as np
import pytest

from tests import make_synthetic as ms
from vision.measure import clean_mask, measure_cracks, measure_mask, trace_skeleton, width_map_2x, widths_at

CRACK_CASES = ["widths", "angled", "meander", "hairline", "no_marker", "marker_120", "tilted"]


def _truth_pairs(golden, name):
    _, labels, meta = golden(name)
    results, skeleton = measure_cracks(labels, meta["mm_per_px"])
    by_id = {r["crack_id"]: r for r in results}
    return [(by_id[c["id"]], c) for c in meta["cracks"]], skeleton, meta


@pytest.mark.parametrize("name", CRACK_CASES)
def test_width_within_one_pixel_on_golden_masks(golden, name):
    pairs, _, _ = _truth_pairs(golden, name)
    for r, c in pairs:
        assert r["max_width_px"] == pytest.approx(c["max_width_px"], abs=1.0), c["id"]
        assert r["mean_width_px"] == pytest.approx(c["mean_width_px"], abs=1.0), c["id"]


@pytest.mark.parametrize("name", CRACK_CASES)
def test_length_within_two_percent_on_golden_masks(golden, name):
    pairs, _, _ = _truth_pairs(golden, name)
    for r, c in pairs:
        assert r["length_px"] == pytest.approx(c["length_px"], rel=0.02), c["id"]


def test_straight_cracks_are_exact(golden):
    """Horizontal 3, 6, 10, 20 px cracks: width exact, length within 0.5%."""
    pairs, _, _ = _truth_pairs(golden, "widths")
    for r, c in pairs:
        assert r["max_width_px"] == c["max_width_px"]
        assert r["length_px"] == pytest.approx(c["length_px"], rel=0.005)
        assert r["branches"] == 1 and r["tips"] == 2


def test_millimetres_follow_the_scale(golden):
    pairs, _, meta = _truth_pairs(golden, "widths")
    for r, c in pairs:
        assert r["max_width_mm"] == pytest.approx(r["max_width_px"] * meta["mm_per_px"], abs=1e-3)
        assert r["max_width_mm"] == pytest.approx(c["max_width_mm"], abs=meta["mm_per_px"])
        assert r["length_mm"] == pytest.approx(c["length_mm"], rel=0.02)
    _, labels, _ = golden("widths")
    results, _ = measure_cracks(labels, None)
    assert all(r["max_width_mm"] is None and r["length_mm"] is None and not r["scale_known"] for r in results)
    json.dumps(results)


def test_resolution_guard(golden):
    for name in ("hairline", "widths"):
        pairs, _, _ = _truth_pairs(golden, name)
        for r, c in pairs:
            assert r["too_thin_for_photo"] == c["too_thin_for_photo"], (name, c["id"])


def test_tapered_crack_max_is_the_wide_end(golden):
    pairs, _, _ = _truth_pairs(golden, "meander")
    r, c = pairs[1]  # 12 -> 9 -> 6 -> 3 px
    assert c["max_width_px"] - 1 <= r["max_width_px"] <= c["max_width_px"] + 1
    assert r["median_width_px"] < r["max_width_px"] - 2


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6, 7, 8, 12])
def test_width_map_is_exact_for_every_integer_width(width):
    mask = np.zeros((60, 200), np.uint8)
    mask[20:20 + width, 10:190] = 1
    r, _ = measure_mask(mask)
    assert r["max_width_px"] == pytest.approx(width, abs=1e-6)
    d = width_map_2x(mask)
    ys = np.full(5, 20 + (width - 1) // 2)
    assert np.allclose(widths_at(d, ys, np.arange(50, 55)), width)


def test_clean_mask_keeps_hairlines_and_closes_gaps():
    mask = np.zeros((100, 300), np.uint8)
    mask[50:52, 10:140] = 255          # 2 px hairline ...
    mask[50:52, 141:290] = 255         # ... with a 1 px gap
    mask[10, 10] = mask[80, 200] = 255  # specks
    out = clean_mask(mask)
    assert out[50:52, 140].all()                     # gap closed
    assert out[10, 10] == 0 and out[80, 200] == 0    # specks gone
    assert (out[:, 100] > 0).sum() == 2              # still 2 px wide (no opening)
    n, _ = cv2.connectedComponents(out)
    assert n == 2


def test_branching_crack_counts_all_arms_and_prunes_spurs():
    """A Y: stem 200 px + two 150 px arms, 6 px wide; plus a 4 px bump that must not count."""
    mask = np.zeros((400, 500), np.uint8)
    cv2.line(mask, (250, 380), (250, 180), 255, 5)
    cv2.line(mask, (250, 180), (144, 74), 255, 5)
    cv2.line(mask, (250, 180), (356, 74), 255, 5)
    mask[300:304, 253:257] = 255   # bump on the stem's side -> skeleton spur
    r, sk = measure_mask(mask)
    true_len = 200 + 2 * np.hypot(106, 106)
    assert r["length_px"] == pytest.approx(true_len, rel=0.03)
    assert r["tips"] == 3 and r["junctions"] >= 1
    assert sk.sum() > 0


def test_trace_skeleton_splits_branches():
    sk = np.zeros((50, 50), bool)
    sk[25, 5:45] = True
    sk[5:25, 25] = True
    g = trace_skeleton(sk)
    kinds = sorted(n["kind"] for n in g["nodes"].values())
    assert kinds.count("tip") == 3 and kinds.count("junction") == 1
    assert len(g["branches"]) == 3


def test_closed_loop_has_no_tips():
    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 60, 255, 4)
    r, _ = measure_mask(mask)
    assert r["tips"] == 0
    assert r["length_px"] == pytest.approx(2 * np.pi * 60, rel=0.03)


def test_detected_masks_measure_within_one_pixel(golden):
    """End to end on the classical detector's masks (not the ground truth)."""
    from vision.marker import find_scale_marker
    from vision.segment import detect_cracks
    for name in ("widths", "angled", "meander", "hairline"):
        img, labels, meta = golden(name)
        det, found = detect_cracks(img, find_scale_marker(img))
        results, _ = measure_cracks(found, meta["mm_per_px"], det["cracks"])
        for c in meta["cracks"]:
            overlap = [r for r in results if (found[labels == c["id"]] == r["crack_id"]).mean() > 0.5]
            assert len(overlap) == 1, (name, c["id"])
            assert overlap[0]["max_width_px"] == pytest.approx(c["max_width_px"], abs=1.0), (name, c["id"])
            assert overlap[0]["length_px"] == pytest.approx(c["length_px"], rel=0.03), (name, c["id"])
