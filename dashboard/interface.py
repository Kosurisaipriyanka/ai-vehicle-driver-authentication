from datetime import datetime
from pathlib import Path
import cv2
import gradio as gr
import numpy as np

from config.settings import ATTEMPTS_DIR, CHALLENGE_PHRASE, FACE_DISTANCE_THRESHOLD, VOICE_SIMILARITY_THRESHOLD
from database.db import initialize_database, get_drivers, log_event, recent_events
from authentication.face_auth import FaceAuthenticator
from authentication.voice_auth import voice_similarity
from authentication.registration import register_driver
from security.telegram_alert import send_telegram_alert

_face_model = None

def _model():
    global _face_model
    if _face_model is None:
        _face_model = FaceAuthenticator(FACE_DISTANCE_THRESHOLD)
    return _face_model

def _enroll(name, face, voice):
    try:
        return f"Registered {register_driver(name, face, voice)}. Both biometrics saved locally."
    except Exception as exc:
        return f"Registration failed: {exc}"

def _save_attempt(frame, kind):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = ATTEMPTS_DIR / f"{stamp}_{kind}.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return str(path)

def _deny(frame, kind, message, driver=None):
    path = _save_attempt(frame, kind)
    log_event(kind.upper(), "DENIED", message, driver, path)
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    _, notification = send_telegram_alert(
        f"{kind}_{driver or 'unknown'}",
        f"🚨 Driver authentication denied\nType: {kind}\nTime: {stamp}\n{message}",
        path)
    return f"❌ ACCESS DENIED\n{message}\n{notification}"

def _verify(frame, voice_audio):
    if frame is None:
        return "Capture a webcam image first."
    if voice_audio is None:
        return f"Record your voice in the Voice verification box. Say: {CHALLENGE_PHRASE}"
    drivers = get_drivers()
    if not drivers:
        return "No drivers registered. Register face and voice first."
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    try:
        live = _model().embedding(bgr)
    except Exception as exc:
        return f"Face check could not run: {exc}"
    best, distance = None, float("inf")
    for driver in drivers:
        reference = cv2.imread(driver["face_path"])
        if reference is None:
            continue
        try:
            score = float(np.linalg.norm(live - _model().embedding(reference)))
            if score < distance:
                best, distance = driver, score
        except Exception:
            continue
    if best is None or distance > FACE_DISTANCE_THRESHOLD:
        return _deny(frame, "unknown_face", f"No registered face matched (distance={distance:.3f}).")
    name = best["name"]
    voice_path = best.get("voice_path")
    if not voice_path or not Path(voice_path).is_file():
        return _deny(frame, "voice_template_missing", "Face matched, but voice template is absent. Second factor denied.", name)
    try:
        score = voice_similarity(voice_audio, voice_path)
    except Exception as exc:
        return _deny(frame, "voice_check_error", f"Face matched {name}; speaker check failed: {exc}", name)
    if score < VOICE_SIMILARITY_THRESHOLD:
        return _deny(frame, "voice_mismatch", f"Face matched {name}, but speaker similarity={score:.3f} (threshold={VOICE_SIMILARITY_THRESHOLD:.2f}).", name)
    log_event("TWO_FACTOR_AUTH", "APPROVED",
              f"Face distance={distance:.3f}; speaker similarity={score:.3f}", name)
    return f"✅ AUTHENTICATED: {name}\nFace distance: {distance:.3f}\nSpeaker similarity: {score:.3f}"

def _events():
    rows = recent_events()
    if not rows:
        return [["—", "—", "—", "No events recorded"]]
    return [[r["created_at"], r["driver_name"] or "Unknown", r["event_type"],
             f'{r["status"]}: {r["details"] or ""}'] for r in rows]

def build_interface():
    initialize_database()
    with gr.Blocks(title="AI Driver Authentication") as app:
        gr.Markdown("# AI Vehicle Driver Authentication\nLocal two-factor face + speaker verification with Telegram alerts.")
        with gr.Tab("Register driver"):
            name = gr.Textbox(label="Driver name")
            face = gr.Image(label="Face photo", sources=["webcam", "upload"], type="numpy")
            voice = gr.Audio(label=f'Say: "{CHALLENGE_PHRASE}"', sources=["microphone", "upload"], type="numpy")
            button = gr.Button("Register both biometrics", variant="primary")
            result = gr.Textbox(label="Registration result")
            button.click(_enroll, [name, face, voice], result)
        with gr.Tab("Verify driver"):
            live = gr.Image(label="Capture live face", sources=["webcam"], type="numpy")
            verify_voice = gr.Audio(
                label=f'Voice verification — record: "{CHALLENGE_PHRASE}"',
                sources=["microphone", "upload"], type="numpy")
            verify_button = gr.Button("Start face + voice verification", variant="primary")
            verify_result = gr.Textbox(label="Result", lines=4)
            verify_button.click(_verify, [live, verify_voice], verify_result)
            gr.Markdown("Capture your face, record the prompted phrase in the voice box, then click the verification button. Both factors are required.")
        with gr.Tab("History"):
            table = gr.Dataframe(headers=["Timestamp (UTC)", "Driver", "Event", "Result / details"], interactive=False)
            refresh = gr.Button("Refresh history")
            refresh.click(_events, outputs=table)
        gr.Markdown("**Prototype only:** no vehicle or ignition integration. Voice matching uses ECAPA-TDNN speaker embeddings; calibrate with multiple genuine and impostor recordings. It is not production-grade or replay-proof.")
    return app
