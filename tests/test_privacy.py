from pathlib import Path

import numpy as np
import pytest

from vision.privacy import anonymize, blur_boxes, detect_faces, yunet_path

FACE = Path(__file__).resolve().parent / "data" / "face_on_wall.jpg"


def _need_model():
    if yunet_path() is None:
        pytest.skip("YuNet model not available (offline?)")


def test_blur_boxes_changes_only_the_box():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    out = blur_boxes(img, [(100, 80, 80, 100)])
    grown = (slice(67, 193), slice(90, 190))                 # box grown by 25%, rounded outwards
    assert not np.array_equal(out[grown], img[grown])
    assert out[grown].std() < 0.5 * img[grown].std()         # detail destroyed
    keep = np.ones(img.shape[:2], bool)
    keep[grown] = False
    assert np.array_equal(out[keep], img[keep])
    assert out is not img


def test_blur_boxes_clips_to_the_image():
    img = np.zeros((100, 100, 3), np.uint8)
    out = blur_boxes(img, [(-20, -20, 50, 50), (90, 90, 40, 40), (500, 500, 10, 10)])
    assert out.shape == img.shape


def test_anonymize_runs_on_a_surface_photo(golden):
    _need_model()
    img, _, _ = golden("widths")
    result, out = anonymize(img)
    assert result["checked"] and result["faces"] == 0
    assert np.array_equal(out, img)


def test_face_is_found_and_blurred():
    _need_model()
    if not FACE.is_file():
        pytest.skip("face test image not present")
    from vision.io import load_image
    img = load_image(FACE)
    faces = detect_faces(img)
    assert len(faces) >= 1 and faces[0]["score"] > 0.6
    result, out = anonymize(img)
    x, y, w, h = (int(v) for v in faces[0]["bbox"])
    assert result["faces"] >= 1
    assert out[y:y + h, x:x + w].std() < 0.6 * img[y:y + h, x:x + w].std()


def test_missing_model_is_reported_not_hidden(monkeypatch):
    import vision.privacy as p
    monkeypatch.setattr(p, "yunet_path", lambda download=True: None)
    img = np.zeros((50, 50, 3), np.uint8)
    result, out = p.anonymize(img)
    assert result["checked"] is False and "not available" in result["note"]
    assert out is img
