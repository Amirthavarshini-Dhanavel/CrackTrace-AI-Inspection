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
