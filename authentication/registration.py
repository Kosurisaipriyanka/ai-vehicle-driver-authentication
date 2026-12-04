import re
from pathlib import Path

import cv2

from config.settings import DRIVERS_DIR
from database.db import add_driver, find_driver


def register_driver(name, face_image):
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_")
    if not clean:
        raise ValueError("Enter a valid driver name.")
    if face_image is None:
        raise ValueError("Capture or upload a face photo.")
    if find_driver(clean):
        raise ValueError("Driver already registered.")

    folder = DRIVERS_DIR / clean
    folder.mkdir(parents=True, exist_ok=True)
    face_path = folder / "face.jpg"
    if not cv2.imwrite(str(face_path), cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("Could not save face image.")

    try:
        add_driver(clean, str(face_path))
    except Exception:
        face_path.unlink(missing_ok=True)
        raise
    return clean
