import time
from pathlib import Path
import requests
from config.settings import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, ALERT_COOLDOWN_SECONDS

_last_sent = {}
def send_telegram_alert(event_key, message, image_path=None):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False, "Telegram is not configured; event saved locally."
    now = time.monotonic()
    if now - _last_sent.get(event_key, 0) < ALERT_COOLDOWN_SECONDS:
        return False, "Telegram alert skipped by cooldown; event remains in history."
    base = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
    try:
        if image_path and Path(image_path).is_file():
            with open(image_path, "rb") as photo:
                response = requests.post(base + "/sendPhoto",
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": message},
                    files={"photo": photo}, timeout=20)
        else:
            response = requests.post(base + "/sendMessage",
                data={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=20)
        response.raise_for_status()
        body = response.json()
        if not body.get("ok"):
            return False, body.get("description", "Telegram API error")
        _last_sent[event_key] = now
        return True, "Telegram alert sent."
    except requests.RequestException as exc:
        return False, f"Telegram delivery failed: {exc}"
