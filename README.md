# CrackTrace

An AI inspection assistant that sees cracks in concrete, measures them in millimeters, decides what should happen next and asks an engineer before acting.

Built for the [OpenCV AI Competition 2026](https://opencv.org/opencv-ai-competition-2026/) with **OpenCV 5**, **AWS Graviton4 + COOL**, and **Amazon Bedrock**.

> Work in progress. Demo link, video, architecture diagram, evaluation and full deployment instructions will be added before submission.

## How it works

1. **Perceive** — OpenCV 5 checks image quality, finds an ArUco scale marker, segments cracks (U-Net via `cv2.dnn`) and measures length and width in mm.
2. **Decide** — an agent (Amazon Bedrock, tools over MCP) uses those results to choose the next step: pick a sharper frame, zoom in, ask for a recapture, or compare with a previous inspection.
3. **Act** — low-risk results are logged; high-severity cracks stop at **engineer approval** before a work order is created.

## Repository layout

```text
vision/     OpenCV 5 tools (pure functions, no web code)
agent/      MCP tool server, Bedrock loop, policy, actions, trace
api/        FastAPI backend
web/        React + Vite + TypeScript UI
training/   U-Net training notebook and ONNX export
models/     ONNX models (not committed; see models/README.md)
bench/      COOL vs stock OpenCV benchmark
eval/       evaluation scripts and agent scenarios
infra/      AWS setup and deployment files
tests/      pytest suite
docs/       report, diagrams, datasets, responsible use
aruco-marker/  printable scale marker
```

## Local development (Windows)

Requires Python 3.11 (matches the COOL environment) and Git.

```powershell
py -3.11 -m venv .cracktrace
.\.cracktrace\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-stock-cv.txt
python -c "import cv2; print(cv2.__version__)"   # must print 5.x
pytest
uvicorn api.main:app --reload                    # http://127.0.0.1:8000/api/health
```

Install only one `opencv-*` pip package per environment. `requirements.txt` deliberately contains no OpenCV: on AWS, COOL provides `cv2`.

Copy `.env.example` to `.env` and fill in values. Never commit `.env`.

## Scale marker

```powershell
python aruco-marker/make_marker.py
```

Open `aruco-marker/print.html`, print at **Actual size**, measure one black square with a ruler, and set `MARKER_MM` in `.env`.

## Tests and golden images

```powershell
pytest                          # all tests; golden images are generated in memory
python tests/make_synthetic.py  # optional: write them to tests/golden/ to look at
python -m vision.io photo.jpg video.mp4 --save   # check that your own files load upright
python -m vision.quality photo.jpg video.mp4 --csv outputs\quality.csv   # blur / exposure / glare verdicts
python -m vision.quality clip.mp4 --best        # sharpest frame -> outputs\clip_best.jpg
python -m vision.enhance photo.jpg --box 1300 1600 300 200   # denoise + zoom a region -> outputs\
python -m vision.marker photo.jpg --marker-mm 49.6   # ArUco scale: mm per pixel, tilted / too far
python -m vision.segment photo.jpg              # classical crack detector -> outputs\<name>_mask.png
python -m vision.measure mask.png --mm-per-px 0.1667   # width / length of each crack in a mask
python -m vision.compare before.jpg after.jpg   # align two photos of the same crack
python -m vision.privacy photo.jpg              # blur faces (downloads the YuNet model once)
```

Run the whole vision pipeline on a photo or a shaky video (best frame with the marker is picked):

```powershell
python -m vision.inspect photo.jpg              # -> outputs\<name>_overlay.jpg, _mask.png, _inspection.json
python -m vision.inspect today.jpg --previous last_month.jpg --marker-mm 49.6   # + growth comparison
```

`tests/make_synthetic.py` builds 17 synthetic concrete images with cracks of exactly known width and length and an ArUco marker of known size (300 px = 50 mm, so 1 px = 0.1667 mm), plus blurry, dark, overexposed, glare, tilted, no-marker, no-crack and stain variants. Each case has a mask, a crack-id label image and a JSON file with the ground truth. The images are deterministic (fixed seed), so they are not committed.

## Datasets

See [docs/DATASETS.md](docs/DATASETS.md). The public datasets (Özgenel segmentation, Özgenel classification, SDNET2018, and the masonry set) are all CC BY 4.0. They are not stored in this repository; only the fixed split lists in `data/splits/` are. After downloading the datasets into `data/public/`:

```powershell
python training/make_splits.py   # regenerates data/splits/*.txt (seed 42, byte-identical)
```

## License

[Apache License 2.0](LICENSE)
