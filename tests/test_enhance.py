import json

import cv2
import numpy as np
import pytest

from vision.enhance import (DENOISE_MAX_PIXELS, auto_zoom, box_to_full, clahe, denoise, enhance,
                            padded_region, to_enhanced_coords, to_full_coords)


# ------------------------------------------------------------------ CLAHE

def test_clahe_raises_local_contrast_and_keeps_colour(golden):
    img, _, _ = golden("widths")
    flat = cv2.convertScaleAbs(img, alpha=0.4, beta=90)  # washed-out, low contrast
    out = clahe(flat)
    assert out.shape == flat.shape and out.dtype == np.uint8
    l_in = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
    l_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    assert l_out[..., 0].std() > 1.3 * l_in[..., 0].std()
    assert np.abs(l_out[..., 1:].astype(int) - l_in[..., 1:].astype(int)).mean() < 1.5  # a, b ~unchanged


def crack_separation(bgr, labels, crack_id=2):
    """(surface mean - crack mean) / surface std, measured in a ring around the crack."""
    crack = labels == crack_id
    ring = cv2.dilate(crack.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~crack
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(float)
    return g[ring].mean() - g[crack].mean(), (g[ring].mean() - g[crack].mean()) / (g[ring].std() + 1e-6)


def test_clahe_darkens_the_crack_but_stretches_texture_more(golden):
    """Why CLAHE is not in the default methods: on the dark case it raises raw crack
    contrast (~1.27x) but the texture spread more, so crack-vs-texture separation falls."""
    img, labels, _ = golden("dark")
    (c_in, s_in), (c_out, s_out) = crack_separation(img, labels), crack_separation(clahe(img), labels)
    assert c_out > 1.2 * c_in
    assert s_out < s_in


@pytest.mark.parametrize("name", ["dark", "widths"])
def test_denoise_improves_crack_separation(golden, name):
    img, labels, _ = golden(name)
    img, labels = img[100:1100, 50:1050], labels[100:1100, 50:1050]
    s_in = crack_separation(img, labels)[1]
    assert crack_separation(denoise(img), labels)[1] > 1.2 * s_in
    assert crack_separation(clahe(denoise(img)), labels)[1] > crack_separation(clahe(img), labels)[1]


# ------------------------------------------------------------------ denoise

def test_denoise_reduces_noise(golden):
    clean = golden("widths")[0][100:600, 100:600]
    rng = np.random.default_rng(0)
    noisy = np.clip(clean + rng.normal(0, 15, clean.shape), 0, 255).astype(np.uint8)
    out = denoise(noisy)
    err = lambda a: np.abs(a.astype(float) - clean.astype(float)).mean()
    assert err(out) < 0.7 * err(noisy)


def test_denoise_refuses_huge_images():
    with pytest.raises(ValueError, match="pass a region"):
        denoise(np.zeros((2500, 2000, 3), np.uint8))


def test_enhance_skips_denoise_on_large_region_with_a_note():
    img = np.zeros((2400, 2400, 3), np.uint8)
    result, out = enhance(img, None, methods=("denoise", "clahe"))
    assert result["methods"] == ["clahe"] and "denoise skipped" in result["notes"][0]
    assert 2400 * 2400 > DENOISE_MAX_PIXELS


# ------------------------------------------------------------------ region and zoom

def test_padded_region_is_clipped_to_the_image():
    assert padded_region((5, 5, 50, 20), (100, 200, 3)) == (0, 0, 71, 41)  # pad = max(16 px, 15%)
    assert padded_region((100, 40, 100, 100), (100, 200, 3)) == (84, 24, 200, 100)
    with pytest.raises(ValueError):
        padded_region((500, 500, 10, 10), (100, 200, 3))
    with pytest.raises(ValueError):
        padded_region((10, 10, 0, 5), (100, 200, 3))


def test_auto_zoom():
    assert auto_zoom(100, 80) == 4.0          # capped
    assert auto_zoom(512, 300) == 2.0
    assert auto_zoom(2000, 500) == 1.0        # never shrinks


def test_enhance_result_describes_the_crop_exactly(golden):
    img, _, _ = golden("widths")
    result, out = enhance(img, (400, 430, 200, 40))
    x, y, w, h = result["region"]
    assert result["offset"] == [x, y] and result["input_size"] == [1600, 1200]
    assert result["output_size"] == [out.shape[1], out.shape[0]]
    assert out.shape[1] == round(w * result["scale"]) and out.shape[0] == round(h * result["scale"])
    assert result["method"] == "denoise+zoom"
    result, _ = enhance(img, (400, 430, 200, 40), methods=("zoom", "clahe", "denoise"))
    assert result["methods"] == ["denoise", "clahe", "zoom"]  # fixed order whatever was asked
    json.dumps(result)


def test_unknown_method_is_rejected(golden):
    with pytest.raises(ValueError, match="unknown methods"):
        enhance(golden("widths")[0], None, methods=("sharpen",))


@pytest.mark.parametrize("zoom", [1.0, 2.0, 2.62564, 4.0])
def test_crack_found_on_zoomed_crop_maps_back_exactly(golden, zoom):
    """Find the 3 px crack's centre on the zoomed crop; map it back; compare with the truth."""
    _, labels, meta = golden("widths")
    crack = meta["cracks"][0]  # 3 px, centreline y = 200
    coverage = (labels == crack["id"]).astype(np.float32)
    result, out = enhance(coverage[..., None].repeat(3, axis=2), (500, 190, 120, 20), methods=("zoom",), zoom=zoom)
    col = out[..., 0][:, out.shape[1] // 2]
    y_out = float(np.average(np.arange(len(col)), weights=np.clip(col, 0, None)))
    x_out = out.shape[1] // 2
    x_full, y_full = to_full_coords([x_out, y_out], result)
    assert abs(y_full - crack["points"][0][1]) <= 0.1
    assert np.allclose(to_enhanced_coords([x_full, y_full], result), [x_out, y_out])


def test_zoom_makes_a_hairline_wider_in_pixels_but_not_in_reality(golden):
    """3 px crack zoomed x4 is ~12 px wide on the output; dividing by scale gives 3 px back."""
    _, labels, meta = golden("widths")
    mask = (labels == 1).astype(np.uint8) * 255
    result, out = enhance(mask[..., None].repeat(3, axis=2), (500, 190, 120, 20), methods=("zoom",), zoom=4)
    width_out = (out[:, out.shape[1] // 2, 0] > 127).sum()
    assert width_out == pytest.approx(12, abs=1)
    assert width_out / result["scale"] == pytest.approx(meta["cracks"][0]["max_width_px"], abs=0.5)


def test_box_to_full_inverts_the_crop_and_zoom(golden):
    img, _, _ = golden("widths")
    result, _ = enhance(img, (300, 300, 100, 60), methods=("zoom",), zoom=3)
    x, y = result["offset"]
    # a box covering crop pixels 10..29 x 5..14 is enhanced box (30, 15, 60, 30) at scale 3
    full = box_to_full((30, 15, 60, 30), result)
    assert np.allclose(full, [x + 10, y + 5, 20, 10])


def test_enhance_never_modifies_the_input(golden):
    img, _, _ = golden("widths")
    before = img.copy()
    enhance(img, (100, 100, 300, 300), methods=("denoise", "clahe", "zoom"))
    assert np.array_equal(img, before)
