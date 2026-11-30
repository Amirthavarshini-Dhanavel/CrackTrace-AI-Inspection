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

## 2026-10-11
- Own data: 1 photo (12 MP, 3000x4000) and 2 shaky videos (720x1280, ~30 fps, 307 and 342 frames) in `data/`.
- Phase 2.2: `vision/quality.py` `assess_quality` + CLI `python -m vision.quality`; 40 tests, 161 total pass.
  - Laplacian variance is not usable as an absolute blur threshold: sharp Ozgenel concrete 39-198 (median 132), sharp own asphalt photo 5542, motion-blurred asphalt frame 271 vs a sharp concrete frame 258.
  - Verdict uses the Crete-Roffet blur effect (re-blur ratio, 0 = sharp). Own OpenCV version (`cv2.blur` + `cv2.Sobel`) matches `skimage.measure.blur_effect` to 1e-7 and is ~2.5x faster (48 vs 120 ms at 1600x1200).
  - Calibration (by eye on video frames): sharp 0.17-0.25, slightly soft 0.30-0.33, motion-blurred 0.33-0.42; sharp Ozgenel photos max 0.327. Threshold 0.33. All 17 golden cases get the expected verdict.
  - Blur on the working copy hides full-res defocus (sigma-3 blur on 12 MP still scores 0.30). `detail_blur_effect` (1024 px full-res centre crop) is reported; limit not set yet because sharp phone photos already score 0.28-0.45 at full res. Needs 50 MP calibration.
  - Exposure/glare limits: dark mean < 40 or > 40% pixels < 10; overexposed mean > 225 or > 30% pixels > 245; glare > 2% pixels with V > 250 (own photo 0.4%, Ozgenel max 0.13%). White marker paper in sun can trip glare: pass the marker box in `ignore_boxes`.
- Phase 2.3: `best_frame_from_video` in `vision/quality.py` (CLI `python -m vision.quality clip.mp4 --best`).
  - Ranked by blur effect on every 3rd frame; top-3 candidates and `sharp_frames` returned; optional `accept(frame)` filter.
  - Own videos: 184655 -> frame 27 (0.178) has **no marker**; with "marker visible" required -> frame 306 (0.1785), 13 detector calls. 184755 -> frame 9 (0.167) with marker. ~5 s per 10 s 720p clip.
  - Blur effect saturates at ~0.75-0.8 for motion blur longer than ~11 px (its re-blur filter length); among such frames video compression decides the order. Irrelevant in practice (sharp_frames = 0 -> recapture).
- Phase 2.4: `vision/enhance.py` `enhance` (CLI `python -m vision.enhance photo.jpg --box X Y W H`).
  - Crop (padding max(16 px, 15%)) -> denoise -> CLAHE -> zoom (auto to 1024 px, max 4x, `fx=fy`). Mapping back within 0.1 px.
  - Crack separation (contrast / texture std) on golden images: original 12.3, CLAHE 5.0, denoise 15.4, denoise+CLAHE 7.9. Default = denoise + zoom; CLAHE optional, to be checked against detector confidence in 2.6.
  - NLM denoise 0.56 s/MP (28 s on 50 MP): refused above 4 MP. CLAHE on full 12 MP: 0.03 s.
  - `cv2.imwrite` returns False on non-ASCII Windows paths (nothing written): added `vision.io.save_image` (imencode + tofile).
  - Own photo: crack partly filled with dry grass -- a real-world challenge for detection later.

## 2026-11-29 (personal project: free stack, no AWS)
- Step 2 (old Phase 2.5-2.11) finished: marker, classical detector, measure, compare, privacy, overlay,
  `python -m vision.inspect`. 311 tests (310 pass, 1 skipped: needs a face photo in `tests/data/`).
- 2.5 `vision/marker.py`: golden scale error median 0.04%, worst 0.57% (60 px marker); corners within 0.25 px.
  Tilt = opposite edges differ > 10% or a corner > 10 deg off 90. In-plane rotation is not tilt (tested 30/90 deg).
  `rectify` warps a tilted view head-on. Own photo: side 208 px -> 0.2403 mm/px; own videos 101 px and 44 px (too far).
- 2.6a `vision/segment.py` classical detector: golden recall 100%, no false cracks on clean surface or stain.
  - The marker's black pattern is detected as cracks when not hidden (at k_sigma 4-5); hidden with the surface colour.
  - Wide crack (own video 184755, ~25 px) was missed with one 51 px window: the crack fills the window. Added a second
    window (1/8 of the image, +0.5 sigma stricter), filling of small interior holes (stones in the crack), contrast
    limit 4.5 -> 3.5 sigma (asphalt crack was only 3.4-3.8 sigma darker than the texture), and "fainter needs longer"
    (up to 4x min length at 3.5 sigma; 3.2 sigma let golden texture through). Crack now found as one 1,367 px piece.
  - Own 12 MP asphalt photo: still 0 cracks (texture sigma 38 vs 12-15 on the videos; main crack filled with grass).
    Left for the U-Net (Step 3); this photo is a good failure case for the evaluation.
- 2.7 `vision/measure.py`: on golden masks width within 0.61 px (mean 0.08), length within 1.2% (mean 0.27%);
  on the detector's own masks width within 1.0 px, length within 2.6%.
  - Width from a 2x-upsampled distance transform (exact for every integer width; plain DT is off by 0.5 px for odd widths).
  - `cv2.approxPolyDP` on an open curve whose ends coincide drops the closing segment (r=60 ring 3% short): loops closed.
- 2.8 `vision/compare.py`: ORB found **0** keypoints on smooth golden concrete (FAST threshold 20); CLAHE before ORB
  gives ~4,600 (matching only). Own video frames 60 vs 306 align with 623 inliers, but width "changed" -15% / +25%
  (0.75-0.95 px) from blur and rounding alone -> `growth_significant` only above 1.5 px x resolution ratio.
- 2.9 `vision/privacy.py`: YuNet (230 KB, MIT) downloaded on first use to `models/` (git-ignored); 0 faces on surfaces.
- 2.10/2.11 overlay + `vision.inspect`: 50 MP image in 3.7 s on the laptop (detector 2.4 s of it); 720p frame < 0.3 s.
- Step 0 (repo reset for the free stack): single `requirements.txt` (pip OpenCV 5 merged, boto3 out, openai + python-dotenv in),
  new `.env.example` (OpenAI-compatible LLM, SQLite, engineer password), `infra/` and `requirements-stock-cv.txt` removed,
  GitHub Actions `tests.yml` + README badge, README rewritten. CLIs load `.env`.
