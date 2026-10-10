# Progress log

## 2026-10-08
- Repository created; project skeleton committed.

## 2026-10-09
- Python 3.11.9 + OpenCV 5.0.0 virtual environment (`.cracktrace`) working.
- Datasets downloaded; segmentation archive extracted (445 usable pairs).
- Fixed splits generated (`training/make_splits.py`, seed 42) with leakage tests.
- Phase 2.0: golden synthetic images (`tests/make_synthetic.py`, 17 cases) + `tests/test_synthetic.py`; 89 tests pass.
  - Found: `cv2.line(thickness=t)` draws t+1 px for even t and t+2 for odd t>1 (3 -> 5, 6 -> 7, 10 -> 11). Cracks are rendered 8x supersampled instead, so straight cracks are exactly t px.
  - ArUco (SUBPIX) corners on sharp synthetic images are within 0.1 px of truth; 1.1 px on the sigma-4 blurred image.
  - Laplacian variance: sharp 233, blurred 1.7, but dark 7.3 and overexposed 54 too. `assess_quality` must check exposure before blur.
- Phase 2.1: `vision/io.py` (`load_image`, `decode_image`, `working_copy`, `to_full`/`to_working`, `video_info`, `iter_video_frames`, CLI `python -m vision.io`); 32 tests, 121 total pass.
  - OpenCV 5 `imread` and `imdecode` both apply EXIF orientation. Reading goes through `np.fromfile` + `imdecode` so non-ASCII Windows paths work.
  - pip OpenCV 5.0.0 has no HEIC/AVIF reader; such files get a clear "set the camera to JPEG" error.
  - Coordinate mapping must use pixel centres: `full = (working + 0.5) / scale - 0.5`. A bare `/ scale` is ~2 px off at S22 scale (0.196).
  - `cv2.resize` with `dsize` gives the rounded short side a slightly different scale (2 px error seen at 1/5); resizing with `fx=fy=scale` keeps both axes exact.
  - Ozgenel segmentation: 181 / 445 photos carry an EXIF rotation; all masks match the **rotated** (upright) photo, 166 would not even match in shape raw. Training must load with EXIF applied (cv2 default; PIL needs `ImageOps.exif_transpose`).
