"""CrackTrace FastAPI application.

Run locally:  uvicorn api.main:app --reload
"""

import cv2
from fastapi import FastAPI

app = FastAPI(title="CrackTrace")


@app.get("/api/health")
def health() -> dict:
    """Report the loaded OpenCV build (version and where cv2 was imported from)."""
    return {
        "status": "ok",
        "opencv_version": cv2.__version__,
        "cv2_path": cv2.__file__,
    }
