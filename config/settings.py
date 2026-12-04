import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / "data"
DRIVERS_DIR = DATA_DIR / "registered_drivers"
ATTEMPTS_DIR = DATA_DIR / "unauthorized_attempts"
DB_PATH = DATA_DIR / "authentication.db"
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
FACE_DISTANCE_THRESHOLD = float(os.getenv("FACE_DISTANCE_THRESHOLD", "0.85"))
VOICE_SIMILARITY_THRESHOLD = float(os.getenv("VOICE_SIMILARITY_THRESHOLD", "0.80"))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", "60"))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
CHALLENGE_PHRASE = "My vehicle access verification"
SAMPLE_RATE = 16000
for folder in (DATA_DIR, DRIVERS_DIR, ATTEMPTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)
