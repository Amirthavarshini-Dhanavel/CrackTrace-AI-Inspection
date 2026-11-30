# CrackTrace

[![tests](https://github.com/Amirthavarshini-Dhanavel/CrackTrace-AI-Inspection/actions/workflows/tests.yml/badge.svg)](https://github.com/Amirthavarshini-Dhanavel/CrackTrace-AI-Inspection/actions/workflows/tests.yml)

An AI inspection assistant that finds concrete cracks, measures them in millimeters with OpenCV 5, and decides the next step with an LLM agent — with an engineer approving serious actions.

Built entirely on free tools and services: **OpenCV 5**, a U-Net run through `cv2.dnn`, an LLM agent over **MCP** using any OpenAI-compatible API (Groq, Gemini, OpenRouter or a local Ollama), **FastAPI** + **React**, deployed in Docker on **Hugging Face Spaces**.

> Work in progress. The vision pipeline works end to end today (`python -m vision.inspect`). The live demo link, video, architecture diagram and evaluation will be added here.

## How it works

1. **Perceive** — OpenCV 5 checks image quality, finds an ArUco scale marker, segments cracks and measures length and width in mm.
2. **Decide** — an agent uses those results to choose the next step: pick a sharper frame, zoom in, ask for a recapture, or compare with a previous inspection. If the LLM is unavailable, a rule-based planner makes the same decisions.
3. **Act** — low-risk results are logged; high-severity cracks stop at **engineer approval** before a work order is created.

CrackTrace assists engineers. It never certifies a structure as safe.

## Status

| Part | State |
|---|---|
| Vision core: I/O, quality, best video frame, enhance, marker, classical detector, measurement, comparison, face blur, overlay | Done, tested (311 tests) |
| U-Net crack model (Kaggle/Colab → ONNX → `cv2.dnn`, published on Hugging Face Hub) | Next |
| Agent (rule-based planner + LLM tool calling over MCP, trace, approvals) | Planned |
| FastAPI backend, React UI, Docker on Hugging Face Spaces | Planned |
| Inference benchmark (OpenCV DNN vs ONNX Runtime, FP32 vs INT8) and evaluation | Planned |

## Repository layout

```text
vision/     OpenCV 5 tools (pure functions, no web code)
agent/      MCP tool server, LLM loop, policy + rule-based planner, actions, trace
api/        FastAPI backend
web/        React + Vite + TypeScript UI
training/   U-Net training notebook, ONNX export, dataset splits
models/     ONNX models (not committed; see models/README.md)
bench/      CPU inference benchmark
eval/       evaluation scripts and agent scenarios
tests/      pytest suite (golden synthetic images generated in memory)
docs/       progress log, datasets, diagrams, responsible use
aruco-marker/  printable scale marker
```

## Local development (Windows)

Requires Python 3.11 and Git.

```powershell
py -3.11 -m venv .cracktrace
.\.cracktrace\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__)"   # must print 5.x
pytest
uvicorn api.main:app --reload                    # http://127.0.0.1:8000/api/health
```

Install only one `opencv-*` pip package per environment (`requirements.txt` uses `opencv-contrib-python-headless`); two of them break `import cv2`.

Copy `.env.example` to `.env` and fill in the values (LLM provider, engineer password, marker size). Never commit `.env`. With `LLM_ENABLED=false` everything runs without any API key.

## Scale marker

```powershell
python aruco-marker/make_marker.py
```

Open `aruco-marker/print.html`, print at **Actual size**, measure one black square with a ruler, and set `MARKER_MM` in `.env`. In the photo the marker should be about 150–300 px wide: under 80 px is reported as "too far".

## Run the vision pipeline

```powershell
python -m vision.inspect photo.jpg              # -> outputs\<name>_overlay.jpg, _mask.png, _inspection.json
python -m vision.inspect clip.mp4               # video: picks the sharpest frame that shows the marker
python -m vision.inspect today.jpg --previous last_month.jpg --marker-mm 49.6   # + growth comparison
```

Single tools:

```powershell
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

## Tests and golden images

```powershell
pytest                          # all tests; golden images are generated in memory
python tests/make_synthetic.py  # optional: write them to tests/golden/ to look at
```

`tests/make_synthetic.py` builds 17 synthetic concrete images with cracks of exactly known width and length and an ArUco marker of known size (300 px = 50 mm, so 1 px = 0.1667 mm), plus blurry, dark, overexposed, glare, tilted, no-marker, no-crack and stain variants. Each case has a mask, a crack-id label image and a JSON file with the ground truth. The images are deterministic (fixed seed), so they are not committed. Tests on your own photos and videos skip when the files are not present (as in GitHub Actions).

## Datasets

See [docs/DATASETS.md](docs/DATASETS.md). The public datasets (Özgenel segmentation, Özgenel classification, SDNET2018, and the masonry set) are all CC BY 4.0. They are not stored in this repository; only the fixed split lists in `data/splits/` are. After downloading the datasets into `data/public/`:

```powershell
python training/make_splits.py   # regenerates data/splits/*.txt (seed 42, byte-identical)
```

## License

[Apache License 2.0](LICENSE)
