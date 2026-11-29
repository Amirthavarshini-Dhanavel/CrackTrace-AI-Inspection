import json

import cv2
import numpy as np
import pytest

from tests import make_synthetic as ms
from vision.marker import find_scale_marker
from vision.segment import ClassicalParams, detect_cracks, detect_cracks_classical, hide_marker, noise_sigma

CRACK_CASES = [n for n in ms.case_names() if n not in ("no_crack", "stain")]


def _detect(golden, name):
    img, labels, meta = golden(name)
    result, found = detect_cracks(img, find_scale_marker(img))
    return img, labels, meta, result, found


@pytest.mark.parametrize("name", CRACK_CASES)
def test_every_crack_is_found(golden, name):
    _, labels, meta, _, found = _detect(golden, name)
    for c in meta["cracks"]:
        truth = labels == c["id"]
        recall = (found[truth] > 0).mean()
        if name == "blurry" and c["max_width_px"] <= 3:
            continue   # sigma-4 blur erases a 3 px crack; assess_quality rejects this photo anyway
        if name == "glare":
            assert recall > 0.4, c["id"]   # parts under the saturated spot are invisible
        else:
            assert recall > 0.98, (name, c["id"], recall)


@pytest.mark.parametrize("name", ["no_crack", "stain"])
def test_no_false_cracks_on_clean_surface_or_stain(golden, name):
    _, _, _, result, found = _detect(golden, name)
    assert result["cracks"] == [] and not found.any()


@pytest.mark.parametrize("name", ["widths", "angled", "meander", "marker_300", "marker_450", "tilted", "dark"])
def test_nothing_but_cracks_is_detected(golden, name):
    _, labels, _, result, found = _detect(golden, name)
    precision = (labels[found > 0] > 0).mean()
    assert precision > 0.9
    assert len(result["cracks"]) == len(np.unique(labels)) - 1


def test_marker_pattern_is_never_a_crack(golden):
    img, _, _ = golden("marker_450")
    marker = find_scale_marker(img)
    x, y, w, h = marker["paper_bbox"]
    _, found = detect_cracks(img, marker)
    assert not found[y:y + h, x:x + w].any()
    # without hiding, a stricter threshold splits the pattern into crack-like bars
    strict = ClassicalParams(k_sigma=5.0)
    assert detect_cracks_classical(img, None, strict)[1][y:y + h, x:x + w].any()
    assert not detect_cracks_classical(img, marker, strict)[1][y:y + h, x:x + w].any()


def test_hide_marker_fills_the_card_with_surface_colour(golden):
    img, _, _ = golden("widths")
    marker = find_scale_marker(img)
    out, hidden = hide_marker(img, marker)
    x, y, w, h = marker["bbox"]
    patch = cv2.cvtColor(out[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    assert patch.std() < 1 and abs(float(patch.mean()) - 150) < 15
    assert hidden[y + h // 2, x + w // 2] == 255
    assert np.array_equal(hide_marker(img, None)[0], img)


def test_result_is_compact_json(golden):
    _, _, _, result, found = _detect(golden, "widths")
    assert found.dtype == np.int32 and found.max() == len(result["cracks"])
    for c in result["cracks"]:
        assert 0 <= c["confidence"] <= 1 and c["elongation"] >= 8
        assert set(c) >= {"id", "bbox", "area_px", "length_px", "confidence"}
    assert len(json.dumps(result)) < 3000


def test_settings_scale_with_image_size(golden):
    """A 2x upscaled photo (closer camera / more megapixels) gives the same cracks."""
    img, labels, meta = golden("widths")
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    result, found = detect_cracks(big, find_scale_marker(big))
    assert detect_cracks(img)[0]["window_px"] == 65 and result["window_px"] == 129
    assert len(result["cracks"]) == 4


def test_wide_crack_needs_the_large_window(golden):
    """A 50 px wide crack fills most of the 65 px window and stops looking dark there."""
    img, _, _ = golden("no_crack")
    img = img.copy()
    band = np.zeros(img.shape[:2], bool)
    band[300:350, 200:1000] = True
    img[band] = (img[band].astype(np.int16) - 60).clip(0, 255).astype(np.uint8)
    marker = find_scale_marker(img)
    found = detect_cracks_classical(img, marker)[1]
    assert (found[band] > 0).mean() > 0.9
    small_only = detect_cracks_classical(img, marker, ClassicalParams(large_window_frac=None))[1]
    assert (small_only[band] > 0).mean() < 0.5


def test_stones_inside_a_crack_are_filled():
    img = np.full((400, 800, 3), 150, np.uint8)
    img[195:215, 100:700] = 60
    img[201:209, 300:306] = 150   # a light stone in the crack
    result, found = detect_cracks_classical(img)
    assert len(result["cracks"]) == 1 and (found[201:209, 300:306] > 0).all()


def test_contrast_threshold_tracks_texture_noise(golden):
    img, _, _ = golden("no_crack")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = cv2.blur(g, (65, 65)) - g
    assert noise_sigma(d * 3) == pytest.approx(3 * noise_sigma(d), rel=0.01)


def test_stricter_threshold_finds_fewer_pixels(golden):
    img, _, _ = golden("meander")
    marker = find_scale_marker(img)
    loose = detect_cracks_classical(img, marker, ClassicalParams(k_sigma=2.5))[1]
    strict = detect_cracks_classical(img, marker, ClassicalParams(k_sigma=5.0))[1]
    assert (strict > 0).sum() < (loose > 0).sum()
