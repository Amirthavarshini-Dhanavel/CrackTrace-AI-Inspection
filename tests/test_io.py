import struct

import cv2
import numpy as np
import pytest

from vision.io import (ImageLoadError, VideoLoadError, decode_image, iter_video_frames, load_image,
                       save_image, to_full, to_working, video_info, working_copy)


def jpeg_with_orientation(img, orientation):
    """JPEG bytes carrying a minimal EXIF block with the given Orientation tag (1-8)."""
    jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tobytes()
    ifd = struct.pack(">H", 1) + struct.pack(">HHIHH", 0x0112, 3, 1, orientation, 0) + struct.pack(">I", 0)
    body = b"Exif\x00\x00" + b"MM\x00\x2a" + struct.pack(">I", 8) + ifd
    return jpg[:2] + b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body + jpg[2:]


@pytest.fixture
def landscape():
    """200x100 image, white band on the left: easy to see where it ends up after rotation."""
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, :50] = 255
    return img


def white_side(img):
    gray = img[..., 0].astype(float)
    sides = {"top": gray[:10].mean(), "bottom": gray[-10:].mean(),
             "left": gray[:, :10].mean(), "right": gray[:, -10:].mean()}
    return max(sides, key=sides.get)


# ------------------------------------------------------------------ load_image

def test_png_round_trip_is_lossless(golden, tmp_path):
    img, _, _ = golden("widths")
    p = tmp_path / "widths.png"
    cv2.imwrite(str(p), img)
    out = load_image(p)
    assert out.dtype == np.uint8 and np.array_equal(out, img)


def test_loads_from_non_ascii_windows_path(tmp_path, landscape):
    folder = tmp_path / "fissure é 写真, site 2"
    folder.mkdir()
    p = folder / "crack.png"
    p.write_bytes(cv2.imencode(".png", landscape)[1].tobytes())
    assert np.array_equal(load_image(p), landscape)


@pytest.mark.parametrize("orientation, shape, side", [
    (1, (100, 200, 3), "left"),    # normal
    (3, (100, 200, 3), "right"),   # rotated 180
    (6, (200, 100, 3), "top"),     # phone held upright: rotate 90 clockwise
    (8, (200, 100, 3), "bottom"),  # rotate 90 counter-clockwise
])
def test_exif_orientation_is_applied(tmp_path, landscape, orientation, shape, side):
    p = tmp_path / f"o{orientation}.jpg"
    p.write_bytes(jpeg_with_orientation(landscape, orientation))
    img = load_image(p)
    assert img.shape == shape and white_side(img) == side


def test_decode_image_applies_exif_too(landscape):
    img = decode_image(jpeg_with_orientation(landscape, 6))
    assert img.shape == (200, 100, 3) and white_side(img) == "top"


def test_grayscale_alpha_and_16bit_become_8bit_bgr(tmp_path):
    cases = {
        "gray.png": np.full((40, 60), 128, np.uint8),
        "rgba.png": np.full((40, 60, 4), 200, np.uint8),
        "deep.png": np.full((40, 60, 3), 40000, np.uint16),
    }
    for name, arr in cases.items():
        p = tmp_path / name
        cv2.imwrite(str(p), arr)
        img = load_image(p)
        assert img.shape == (40, 60, 3) and img.dtype == np.uint8, name


def test_missing_file_names_the_path(tmp_path):
    with pytest.raises(ImageLoadError, match="nope.jpg: file not found"):
        load_image(tmp_path / "nope.jpg")


@pytest.mark.parametrize("data, message", [
    (b"", "empty"),
    (b"this is not an image" * 10, "not a readable image"),
    (b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 64, "HEIC"),
    (b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1" + b"\x00" * 64, "AVIF"),
])
def test_unreadable_files_raise_clear_errors(tmp_path, data, message):
    p = tmp_path / "bad.jpg"
    p.write_bytes(data)
    with pytest.raises(ImageLoadError, match=message):
        load_image(p)


@pytest.mark.parametrize("name", ["a.png", "b.jpg"])
def test_save_image_handles_non_ascii_paths_and_creates_folders(tmp_path, landscape, name):
    p = save_image(tmp_path / "new folder" / "fissure é 写真" / name, landscape)
    out = load_image(p)
    assert out.shape == landscape.shape
    if name.endswith(".png"):
        assert np.array_equal(out, landscape)


def test_save_image_rejects_unknown_extension(tmp_path, landscape):
    with pytest.raises(ValueError):
        save_image(tmp_path / "x.notanimage", landscape)


def test_image_load_error_is_a_value_error():
    assert issubclass(ImageLoadError, ValueError)


# ------------------------------------------------------------------ working_copy

@pytest.mark.parametrize("w, h, expected", [
    (8160, 6120, (1600, 1200)),   # Samsung S22 50MP, 3:4
    (6120, 8160, (1200, 1600)),   # same, portrait
    (4000, 3000, (1600, 1200)),
    (1920, 1080, (1600, 900)),
])
def test_working_copy_caps_longest_side(w, h, expected):
    img = np.zeros((h, w, 3), np.uint8)
    small, scale = working_copy(img)
    assert (small.shape[1], small.shape[0]) == expected
    assert scale == pytest.approx(1600 / max(w, h))
    assert small.shape[1] == round(w * scale) and small.shape[0] == round(h * scale)


def test_working_copy_never_upscales_and_returns_a_copy():
    img = np.zeros((900, 1200, 3), np.uint8)
    small, scale = working_copy(img)
    assert scale == 1.0 and small.shape == img.shape
    small[:] = 255
    assert img.max() == 0


def test_working_copy_does_not_modify_the_original(golden):
    img, _, _ = golden("widths")
    before = img.copy()
    working_copy(img, max_side=800)
    assert np.array_equal(img, before)


@pytest.mark.parametrize("max_side", [800, 400, 314])  # 314 / 1600 = S22-like scale 0.196
def test_to_full_maps_working_points_back_exactly(golden, max_side):
    """Find a crack's centre in the working copy and map it back to full resolution."""
    _, labels, meta = golden("widths")
    crack = meta["cracks"][3]  # 20 px wide, centreline at y = 950.5
    coverage, scale = working_copy((labels == crack["id"]).astype(np.float32), max_side=max_side)
    x_small = int(round(to_working([crack["points"][0][0] + 400, 0], scale)[0]))
    column = coverage[:, x_small]
    y_small = float(np.average(np.arange(len(column)), weights=column))

    _, y_back = to_full([x_small, y_small], scale)
    assert abs(y_back - crack["points"][0][1]) <= 0.1
    if scale < 0.5:
        assert abs(y_small / scale - crack["points"][0][1]) > 1.0  # the naive mapping really is wrong


def test_to_working_and_to_full_are_inverses():
    pts = np.array([[0, 0], [8159, 6119], [123.4, 567.8]])
    for scale in (1.0, 0.5, 1600 / 8160):
        assert np.allclose(to_full(to_working(pts, scale), scale), pts)
    assert np.allclose(to_working([[-0.5, -0.5], [8159.5, 6119.5]], 1600 / 8160), [[-0.5, -0.5], [1599.5, 1199.5]])


# ------------------------------------------------------------------ video

@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """30-frame MJPG video at 10 fps; frame i has brightness 8*i so frames are identifiable."""
    p = tmp_path_factory.mktemp("video") / "shaky.avi"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert writer.isOpened()
    for i in range(30):
        writer.write(np.full((240, 320, 3), 8 * i, np.uint8))
    writer.release()
    return p


def frame_number(frame):
    return round(frame.mean() / 8)


@pytest.mark.parametrize("step", [1, 3, 5, 7])
def test_iter_video_frames_yields_every_step_th_frame(video, step):
    got = list(iter_video_frames(video, step))
    assert [i for i, _ in got] == list(range(0, 30, step))
    assert all(frame_number(f) == i for i, f in got)
    assert all(f.shape == (240, 320, 3) and f.dtype == np.uint8 for _, f in got)


def test_iter_video_frames_rejects_bad_step(video):
    with pytest.raises(ValueError):
        next(iter_video_frames(video, 0))


def test_video_info(video):
    info = video_info(video)
    assert (info["width"], info["height"], info["frame_count"]) == (320, 240, 30)
    assert info["fps"] == pytest.approx(10)


def test_video_from_non_ascii_path(tmp_path, video):
    folder = tmp_path / "vidéo 写真"
    folder.mkdir()
    p = folder / "clip.avi"
    p.write_bytes(video.read_bytes())
    assert len(list(iter_video_frames(p, 10))) == 3


def test_bad_videos_raise_clear_errors(tmp_path):
    with pytest.raises(VideoLoadError, match="file not found"):
        next(iter_video_frames(tmp_path / "missing.mp4"))
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video" * 100)
    with pytest.raises(VideoLoadError, match="cannot open"):
        video_info(junk)
