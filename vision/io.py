"""Image and video loading: EXIF orientation, working copies, frame iteration.

Two image sizes are used throughout CrackTrace:
- the **full-resolution** image from `load_image`, used for every millimetre measurement;
- a **working copy** from `working_copy` (longest side <= 1600 px), used for quality
  checks and other fast steps. Map coordinates between them with `to_full` / `to_working`,
  not a bare `/ scale` (that is off by ~2 px on a 50MP photo).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

WORKING_MAX_SIDE = 1600
MAX_IMAGE_PIXELS = 120_000_000  # 50MP phone photos are ~50M; refuse anything absurd


class ImageLoadError(ValueError):
    """The file could not be decoded as an image (missing, corrupt or unsupported)."""


class VideoLoadError(ValueError):
    """The file could not be opened as a video."""


def _sniff_unsupported(data: bytes) -> str | None:
    head = data[:32]
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in {b"heic", b"heix", b"hevc", b"heim", b"heis", b"mif1", b"msf1"}:
            return "HEIC/HEIF photo; set the phone camera to save JPEG (Samsung: Camera settings > Advanced picture options > High efficiency pictures OFF)"
        if brand in {b"avif", b"avis"}:
            return "AVIF image; export it as JPEG or PNG"
    return None


def decode_image(data: bytes, name: str = "upload") -> np.ndarray:
    """Decode encoded image bytes (JPEG/PNG/...) to 8-bit BGR, applying EXIF orientation."""
    if not data:
        raise ImageLoadError(f"{name}: file is empty")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        reason = _sniff_unsupported(data) or "not a readable image (corrupt or unsupported format)"
        raise ImageLoadError(f"{name}: {reason}")
    if img.shape[0] * img.shape[1] > MAX_IMAGE_PIXELS:
        raise ImageLoadError(f"{name}: {img.shape[1]}x{img.shape[0]} exceeds {MAX_IMAGE_PIXELS:,} pixels")
    return img


def load_image(path: str | Path) -> np.ndarray:
    """Load an image at full resolution as 8-bit BGR, upright per its EXIF orientation.

    Reads the bytes with NumPy and decodes with `cv2.imdecode`, because `cv2.imread` on
    Windows cannot open paths containing non-ASCII characters. Both apply EXIF rotation.
    """
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError(f"{path}: file not found")
    return decode_image(np.fromfile(path, dtype=np.uint8).tobytes(), name=str(path))


def save_image(path: str | Path, img: np.ndarray, jpeg_quality: int = 95) -> Path:
    """Write an image (format from the extension), creating folders as needed.

    Encodes with `cv2.imencode` and writes with NumPy, because `cv2.imwrite` on Windows
    fails silently for paths with non-ASCII characters.
    """
    path = Path(path)
    ext = path.suffix.lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ext in {".jpg", ".jpeg"} else []
    try:
        ok, buf = cv2.imencode(ext, img, params)
    except cv2.error:
        ok = False
    if not ok:
        raise ValueError(f"{path}: cannot encode image as {ext}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(path)
    return path


def working_copy(img: np.ndarray, max_side: int = WORKING_MAX_SIDE) -> tuple[np.ndarray, float]:
    """Downscaled copy whose longest side is at most `max_side`, plus its scale factor.

    `scale` = working size / full size (1.0 if no resize was needed; never upscales).
    Use `to_full` / `to_working` to map points. Lengths in pixels just divide by `scale`.
    Always use the same `max_side` for quality checks, or blur thresholds drift.
    """
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img.copy(), 1.0
    scale = max_side / longest
    # fx/fy (not dsize) so OpenCV maps both axes with exactly `scale`; with dsize the
    # rounded short side gives that axis a slightly different scale (~2 px off at 1/5).
    small = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small, scale


def to_working(points, scale: float) -> np.ndarray:
    """Full-resolution (x, y) points -> working-copy points.

    Pixel centres sit at integer coordinates, so pixel edges (-0.5) are what scale."""
    return (np.asarray(points, np.float64) + 0.5) * scale - 0.5


def to_full(points, scale: float) -> np.ndarray:
    """Working-copy (x, y) points -> full-resolution points (inverse of `to_working`)."""
    return (np.asarray(points, np.float64) + 0.5) / scale - 0.5


def video_info(path: str | Path) -> dict:
    """Frame count, fps and frame size reported by the container (counts can be estimates)."""
    cap = _open_video(path)
    try:
        return {
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "backend": cap.getBackendName(),
        }
    finally:
        cap.release()


def iter_video_frames(path: str | Path, step: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `(frame_index, bgr_frame)` for every `step`-th frame, starting at frame 0.

    Skipped frames are only grabbed, not converted, which is faster than reading them.
    The FFmpeg backend applies the phone's rotation metadata, so frames come out upright.
    """
    if step < 1:
        raise ValueError("step must be >= 1")
    cap = _open_video(path)
    try:
        index = 0
        while cap.grab():
            if index % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield index, frame
            index += 1
    finally:
        cap.release()


VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp"}


def main(argv=None):
    """Quick manual check: `python -m vision.io photo.jpg [video.mp4 ...] [--save]`."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--step", type=int, default=5, help="video frame step")
    ap.add_argument("--save", action="store_true", help="write the working copy / first frame to outputs/")
    args = ap.parse_args(argv)
    out_dir = Path("outputs")

    for f in args.files:
        try:
            if f.suffix.lower() in VIDEO_SUFFIXES:
                info = video_info(f)
                frames = list(i for i, _ in iter_video_frames(f, args.step))
                print(f"{f.name}: video {info['width']}x{info['height']} @ {info['fps']:.1f} fps, "
                      f"{info['frame_count']} frames ({info['backend']}); step {args.step} -> {len(frames)} frames")
                if args.save:
                    out_dir.mkdir(exist_ok=True)
                    _, first = next(iter_video_frames(f, 1))
                    cv2.imwrite(str(out_dir / f"{f.stem}_frame0.jpg"), first)
            else:
                img = load_image(f)
                small, scale = working_copy(img)
                h, w = img.shape[:2]
                orient = "portrait" if h > w else "landscape"
                print(f"{f.name}: {w}x{h} ({w * h / 1e6:.1f} MP, {orient}) -> working "
                      f"{small.shape[1]}x{small.shape[0]}, scale {scale:.4f}")
                if args.save:
                    out_dir.mkdir(exist_ok=True)
                    cv2.imwrite(str(out_dir / f"{f.stem}_working.jpg"), small)
        except (ImageLoadError, VideoLoadError) as e:
            print(f"ERROR {e}")
    if args.save:
        print(f"Saved previews to {out_dir.resolve()}")


def _open_video(path: str | Path) -> cv2.VideoCapture:
    path = Path(path)
    if not path.is_file():
        raise VideoLoadError(f"{path}: file not found")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoLoadError(f"{path}: cannot open as video (unsupported codec or corrupt file)")
    return cap


if __name__ == "__main__":
    main()
