"""Generate marker-id0.png (ArUco DICT_4X4_50, id 0) for print.html.

Usage:  python aruco-marker/make_marker.py
"""

from pathlib import Path

import cv2

MARKER_ID = 0
SIDE_PX = 600

out = Path(__file__).with_name("marker-id0.png")
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
img = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, SIDE_PX)
cv2.imwrite(str(out), img)
print(f"Wrote {out} ({SIDE_PX}x{SIDE_PX} px, id {MARKER_ID})")
