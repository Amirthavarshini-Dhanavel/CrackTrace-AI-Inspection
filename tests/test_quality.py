import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests import make_synthetic as ms
from vision.io import iter_video_frames
from vision.quality import (DEFAULT_THRESHOLDS, QualityThresholds, assess_quality, blur_effect,
                            laplacian_variance)

DATA = Path(__file__).resolve().parents[1] / "data"


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


@pytest.mark.parametrize("name", ms.case_names())
def test_golden_verdicts(golden, name):
    img, _, meta = golden(name)
    q = assess_quality(img)
    assert q["verdict"] == meta["expected"]["quality_verdict"], q["reasons"]


def test_gaussian_blurred_copy_scores_lower_and_is_blurry(golden):
    """Checklist test: a GaussianBlur-ed copy of a sharp image gets a worse score and 'blurry'."""
    sharp, _, _ = golden("widths")
    soft = cv2.GaussianBlur(sharp, (0, 0), 3)
    a, b = assess_quality(sharp), assess_quality(soft)
    assert a["verdict"] == "ok" and b["verdict"] == "blurry"
    assert b["blur_score"] < a["blur_score"] and b["blur_effect"] > a["blur_effect"]


def test_horizontal_motion_blur_is_blurry(golden):
    sharp, _, _ = golden("angled")
    kernel = np.zeros((1, 15), np.float32)
    kernel[0, :] = 1 / 15
    assert assess_quality(cv2.filter2D(sharp, -1, kernel))["verdict"] == "blurry"


def test_blur_effect_grows_with_blur(golden):
    g = gray(golden("widths")[0])
    scores = [blur_effect(g if s == 0 else cv2.GaussianBlur(g, (0, 0), s))[0] for s in (0, 0.8, 1.5, 3, 6)]
    assert scores == sorted(scores) and scores[0] < 0.3 and scores[-1] > 0.6


def test_blur_effect_matches_scikit_image(golden):
    from skimage.measure import blur_effect as sk_blur_effect
    for name in ("widths", "blurry", "stain"):
        g = gray(golden(name)[0])
        assert blur_effect(g)[0] == pytest.approx(sk_blur_effect(g), abs=1e-5)


def test_blur_effect_ignores_texture_strength_unlike_laplacian(golden):
    """Same sharpness, 3x the texture contrast: Laplacian variance jumps >5x, blur effect barely moves."""
    g = gray(golden("no_crack")[0])[:, :1000].astype(np.float32)  # texture only, left of the marker
    strong = np.clip((g - g.mean()) * 3 + g.mean(), 0, 255).astype(np.uint8)
    weak = g.astype(np.uint8)
    assert laplacian_variance(strong) > 5 * laplacian_variance(weak)
    assert abs(blur_effect(strong)[0] - blur_effect(weak)[0]) < 0.05


def test_dark_wins_over_blurry_but_both_are_reported(golden):
    img = cv2.GaussianBlur(golden("dark")[0], (0, 0), 4)
    q = assess_quality(img)
    assert q["verdict"] == "dark" and q["problems"] == ["dark", "blurry"]
    assert len(q["reasons"]) == 2 and "add light" in q["hint"]


def test_dark_image_is_not_called_blurry(golden):
    """The Laplacian variance of the dark case is 7 (would be 'blurry' at <100); blur effect is fine."""
    q = assess_quality(golden("dark")[0])
    assert q["blur_score"] < 100 and "blurry" not in q["problems"]


def test_overexposed_is_not_also_called_glare(golden):
    q = assess_quality(golden("overexposed")[0])
    assert q["problems"] == ["overexposed"]


def test_ignore_boxes_removes_the_glare_spot(golden):
    img, _, _ = golden("glare")
    assert assess_quality(img)["verdict"] == "glare"
    q = assess_quality(img, ignore_boxes=[(150, 250, 760, 620)])
    assert q["verdict"] == "ok" and q["glare_ratio"] < DEFAULT_THRESHOLDS.glare_ratio


def test_bright_marker_paper_is_glare_unless_ignored(golden):
    img, _, meta = golden("no_crack")
    x, y, w, h = (int(round(v + 0.5)) if i < 2 else int(round(v)) for i, v in enumerate(meta["marker"]["paper_bbox"]))
    burnt = img.copy()
    paper = burnt[y:y + h, x:x + w]
    paper[paper > 127] = 255  # paper in direct sun
    assert assess_quality(burnt)["verdict"] == "glare"
    assert assess_quality(burnt, ignore_boxes=[(x, y, w, h)])["verdict"] == "ok"


def test_ignore_boxes_are_in_full_resolution_coordinates(golden):
    img, _, _ = golden("glare")
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)  # 3200x2400 -> working 1600x1200
    q = assess_quality(big, ignore_boxes=[(300, 500, 1520, 1240)])
    assert q["analysed_size"] == [1600, 1200] and q["verdict"] == "ok"


def test_ignore_boxes_covering_everything_is_an_error(golden):
    with pytest.raises(ValueError):
        assess_quality(golden("widths")[0], ignore_boxes=[(0, 0, 1600, 1200)])


def test_result_is_compact_json(golden):
    q = assess_quality(golden("glare")[0])
    assert set(q) >= {"blur_score", "blur_effect", "mean_brightness", "dark_ratio", "bright_ratio",
                      "glare_ratio", "verdict", "reasons"}
    assert len(json.dumps(q)) < 1200


def test_custom_thresholds(golden):
    img = golden("widths")[0]
    assert assess_quality(img, QualityThresholds(blur_effect=0.2))["verdict"] == "blurry"


def test_large_image_is_analysed_at_working_size(golden):
    img = cv2.resize(golden("widths")[0], None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    q = assess_quality(img)
    assert q["analysed_size"] == [1600, 1200] and q["verdict"] == "ok"


def test_detail_blur_catches_what_the_working_copy_hides(golden):
    """Full-res blur that vanishes after downscaling still shows in detail_blur_effect."""
    big = cv2.resize(golden("widths")[0], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(big, (0, 0), 3)
    a, b = assess_quality(big), assess_quality(soft)
    assert b["verdict"] == "ok"
    assert b["detail_blur_effect"] > a["detail_blur_effect"] + 0.1


# Your own clips (data/ is git-ignored): skipped on machines that don't have them.
OWN_FRAMES = [
    ("20261011_184655.mp4", 306, "ok"), ("20261011_184655.mp4", 241, "blurry"),
    ("20261011_184655.mp4", 37, "blurry"),
    ("20261011_184755.mp4", 3, "ok"), ("20261011_184755.mp4", 211, "blurry"),
    ("20261011_184755.mp4", 100, "blurry"),
]


@pytest.mark.parametrize("video, frame, verdict", OWN_FRAMES)
def test_own_video_frames_judged_like_by_eye(video, frame, verdict):
    path = DATA / video
    if not path.exists():
        pytest.skip(f"{video} not present")
    img = next(f for i, f in iter_video_frames(path, 1) if i == frame)
    assert assess_quality(img)["verdict"] == verdict


def test_own_photo_is_ok():
    path = DATA / "20261009_184519.jpg"
    if not path.exists():
        pytest.skip("own photo not present")
    from vision.io import load_image
    q = assess_quality(load_image(path))
    assert q["verdict"] == "ok", q["reasons"]
