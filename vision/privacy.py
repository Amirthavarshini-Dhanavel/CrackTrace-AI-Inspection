"""Tool `anonymize`: blur faces before a photo is stored or shown.

Faces are found with YuNet (`cv2.FaceDetectorYN`, OpenCV model zoo, MIT license) on the
1600 px working copy, then each face box (grown by 25%) is blurred at full resolution.
A face too small to find at 1600 px is also too small to recognise.

The model (230 KB) is downloaded to `models/` on first use; it is not committed.
If it cannot be loaded, `anonymize` returns the image unchanged with `checked=False`, so
the caller can decide (the API refuses to store unchecked uploads).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from vision.io import to_full, working_copy

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URLS = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
)
SCORE_THRESHOLD = 0.6
NMS_THRESHOLD = 0.3
BOX_GROW = 0.25

_detector_cache: dict = {}


def yunet_path(download: bool = True) -> Path | None:
    """Path of the YuNet model, downloading it into models/ if missing (None if impossible)."""
    path = MODEL_DIR / YUNET_FILE
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    if not download:
        return None
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for url in YUNET_URLS:
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            if len(data) > 100_000 and data[:1] != b"<":   # not an HTML error page / LFS pointer
                path.write_bytes(data)
                return path
        except OSError:
            continue
    return None


def _detector(size, score_threshold: float):
    path = yunet_path()
    if path is None:
        return None
    key = (str(path), score_threshold)
    det = _detector_cache.get(key)
    if det is None:
        det = cv2.FaceDetectorYN.create(str(path), "", tuple(size), score_threshold, NMS_THRESHOLD, 5000)
        _detector_cache[key] = det
    det.setInputSize(tuple(size))
    return det


def detect_faces(img: np.ndarray, score_threshold: float = SCORE_THRESHOLD):
    """Face boxes in full-resolution pixels: list of {bbox [x, y, w, h], score}; None if no model."""
    small, scale = working_copy(img)
    h, w = small.shape[:2]
    det = _detector((w, h), score_threshold)
    if det is None:
        return None
    _, faces = det.detect(small)
    out = []
    for f in faces if faces is not None else []:
        x, y, fw, fh = (float(v) for v in f[:4])
        (fx0, fy0), (fx1, fy1) = to_full([[x - 0.5, y - 0.5], [x + fw - 0.5, y + fh - 0.5]], scale)
        out.append({"bbox": [round(fx0 + 0.5, 1), round(fy0 + 0.5, 1), round(fx1 - fx0, 1), round(fy1 - fy0, 1)],
                    "score": round(float(f[-1]), 3)})
    return out


def blur_boxes(img: np.ndarray, boxes, grow: float = BOX_GROW) -> np.ndarray:
    """Copy of `img` with each (x, y, w, h) box, grown by `grow`, strongly blurred."""
    out = img.copy()
    H, W = img.shape[:2]
    for x, y, w, h in boxes:
        gx, gy = w * grow / 2, h * grow / 2
        x0, y0 = max(int(x - gx), 0), max(int(y - gy), 0)
        x1, y1 = min(int(np.ceil(x + w + gx)), W), min(int(np.ceil(y + h + gy)), H)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = out[y0:y1, x0:x1]
        # pixelate then blur: irreversible, and cheap even for a large face on a 50 MP photo
        small = cv2.resize(roi, (max((x1 - x0) // 16, 1), max((y1 - y0) // 16, 1)), interpolation=cv2.INTER_AREA)
        roi[:] = cv2.GaussianBlur(cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR),
                                  (0, 0), max(x1 - x0, y1 - y0) / 20)
    return out


def anonymize(img: np.ndarray, score_threshold: float = SCORE_THRESHOLD):
    """Tool `anonymize`: returns `(result, image)` with faces blurred.

    result = {checked (False if the model is unavailable), faces (count), boxes, method}.
    """
    faces = detect_faces(img, score_threshold)
    if faces is None:
        return {"checked": False, "faces": 0, "boxes": [], "method": "yunet",
                "note": f"face model {YUNET_FILE} not available; image not anonymized"}, img
    boxes = [f["bbox"] for f in faces]
    out = blur_boxes(img, boxes) if boxes else img
    return {"checked": True, "faces": len(boxes), "boxes": faces, "method": "yunet"}, out


def main(argv=None):
    """Blur faces: `python -m vision.privacy photo.jpg` -> outputs/<name>_anon.jpg (or --download only)."""
    import argparse

    from vision.io import load_image, save_image

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--download", action="store_true", help="only download the YuNet model")
    args = ap.parse_args(argv)
    path = yunet_path()
    print(f"YuNet model: {path or 'NOT AVAILABLE'}")
    if args.download:
        return
    for f in args.files:
        result, out = anonymize(load_image(f))
        saved = save_image(Path("outputs") / f"{f.stem}_anon.jpg", out)
        print(f"{f.name}: {result['faces']} face(s) blurred -> {saved}")


if __name__ == "__main__":
    main()
