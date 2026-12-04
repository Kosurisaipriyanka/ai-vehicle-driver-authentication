import re
from pathlib import Path
import cv2
from config.settings import DRIVERS_DIR
from database.db import add_driver, find_driver
from authentication.voice_auth import save_voice_template

def register_driver(name, face_image, voice_audio):
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_")
    if not clean:
        raise ValueError("Enter a valid driver name.")
    if face_image is None:
        raise ValueError("Capture or upload a face photo.")
    if voice_audio is None or len(voice_audio) == 0:
        raise ValueError("Record a voice sample; both factors are required.")
    if find_driver(clean):
        raise ValueError("Driver already registered.")
    folder = DRIVERS_DIR / clean
    folder.mkdir(parents=True, exist_ok=True)
    face_path, voice_path = folder / "face.jpg", folder / "voice.wav"
    if not cv2.imwrite(str(face_path), cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("Could not save face image.")
    save_voice_template(voice_audio, voice_path)
    try:
        add_driver(clean, str(face_path), str(voice_path))
    except Exception:
        face_path.unlink(missing_ok=True)
        voice_path.unlink(missing_ok=True)
        raise
    return clean
