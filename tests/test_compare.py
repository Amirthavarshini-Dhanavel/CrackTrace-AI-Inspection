import json

import cv2
import numpy as np
import pytest

from vision.compare import align_images, compare_with_previous, warp_mask

# a mild change of viewpoint: small rotation, scale, shift and perspective
H_TRUE = np.array([[1.03, 0.04, -25.0], [-0.03, 1.02, 18.0], [1.5e-5, -1.0e-5, 1.0]])


def _warp(img, H, interp=cv2.INTER_LINEAR):
    return cv2.warpPerspective(img, H, (img.shape[1], img.shape[0]), flags=interp, borderMode=cv2.BORDER_REFLECT)


def _corner_error(H_est, H_true, shape):
    h, w = shape[:2]
    pts = np.array([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1], [w / 2, h / 2]]], np.float64)
    return float(np.abs(cv2.perspectiveTransform(pts, np.asarray(H_est)) - cv2.perspectiveTransform(pts, H_true)).max())


def test_alignment_recovers_a_known_homography(golden):
    prev, _, _ = golden("meander")
    now = _warp(prev, H_TRUE)
    al = align_images(prev, now)
    assert al["aligned"] and al["inliers"] >= 100
    assert _corner_error(al["homography"], H_TRUE, prev.shape) < 1.5
    json.dumps(al)


def test_same_crack_shows_no_growth(golden):
    prev, labels, meta = golden("widths")
    now = _warp(prev, H_TRUE)
    prev_mask = np.where(labels == 3, 255, 0).astype(np.uint8)          # the 10 px crack
    now_mask = warp_mask(prev_mask, H_TRUE, now.shape)
    result, overlay = compare_with_previous(prev, prev_mask, now, now_mask, mm_per_px=meta["mm_per_px"])
    assert result["aligned"]
    assert abs(result["width_change_px"]) <= 0.5
    assert abs(result["growth_pct"]) < 6
    assert not result["growth_significant"] and result["resolution_ratio"] == pytest.approx(1.026, abs=0.02)
    assert result["new_length_px"] < 15
    assert overlay.shape == now.shape


def test_widened_crack_shows_growth(golden):
    prev, labels, meta = golden("widths")
    now = _warp(prev, H_TRUE)
    prev_mask = np.where(labels == 2, 255, 0).astype(np.uint8)          # the 6 px crack
    wider = cv2.dilate(warp_mask(prev_mask, H_TRUE, now.shape), np.ones((3, 3), np.uint8))  # +1 px each side
    result, _ = compare_with_previous(prev, prev_mask, now, wider, mm_per_px=meta["mm_per_px"])
    assert result["width_change_px"] == pytest.approx(2.0, abs=0.75)
    assert result["growth_pct"] > 20 and result["growth_significant"]
    assert result["width_change_mm"] == pytest.approx(result["width_change_px"] * meta["mm_per_px"], abs=1e-3)


def test_extended_crack_reports_new_length(golden):
    prev, labels, meta = golden("widths")
    prev_mask = np.where(labels == 2, 255, 0).astype(np.uint8)
    longer = prev_mask.copy()
    longer[448:454, 1000:1150] = 255                                    # 150 px extension of the 6 px crack
    result, _ = compare_with_previous(prev, prev_mask, prev.copy(), longer, mm_per_px=meta["mm_per_px"])
    assert result["new_length_px"] == pytest.approx(150, abs=15)
    assert result["length_change_px"] == pytest.approx(150, abs=15)


def test_unrelated_photos_are_not_aligned(golden):
    a, _, _ = golden("no_crack")
    b, _, _ = golden("stain")
    a = a[:, :1000]  # left of the marker: the marker itself would match in both
    b = b[:, :1000]
    result, overlay = compare_with_previous(a, np.zeros(a.shape[:2], np.uint8), b, np.zeros(b.shape[:2], np.uint8))
    assert not result["aligned"] and overlay is None
    assert "need" in result["reason"]


def test_blank_image_has_no_features():
    blank = np.full((400, 400, 3), 128, np.uint8)
    al = align_images(blank, blank)
    assert not al["aligned"] and "features" in al["reason"]


def test_working_copy_homography_maps_full_resolution(golden):
    """Photos above 1600 px are aligned on working copies; H must still be in full-res pixels."""
    prev, _, _ = golden("angled")
    prev = cv2.resize(prev, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    now = _warp(prev, H_TRUE)
    al = align_images(prev, now)
    assert al["aligned"] and _corner_error(al["homography"], H_TRUE, prev.shape) < 3.0
