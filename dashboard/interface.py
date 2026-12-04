from datetime import datetime

import cv2
import gradio as gr
import numpy as np

from config.settings import ATTEMPTS_DIR, FACE_DISTANCE_THRESHOLD
from database.db import initialize_database, get_drivers, log_event, recent_events
from authentication.face_auth import FaceAuthenticator
from authentication.registration import register_driver
from security.telegram_alert import send_telegram_alert

_face_model = None


def _model():
    global _face_model
    if _face_model is None:
        _face_model = FaceAuthenticator(FACE_DISTANCE_THRESHOLD)
    return _face_model


def _enroll(name, face):
    try:
        return f"Registered {register_driver(name, face)}. Face data saved locally."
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
        f"🚨 Face authentication denied\nType: {kind}\nTime: {stamp}\n{message}",
        path,
    )
    return f"❌ ACCESS DENIED\n{message}\n{notification}"


def _verify(frame):
    if frame is None:
        return "Capture a webcam image first."
    drivers = get_drivers()
    if not drivers:
        return "No drivers registered. Register a face first."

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
        return _deny(
            frame, "unknown_face",
            f"No registered face matched (distance={distance:.3f}).",
        )

    name = best["name"]
    log_event(
        "FACE_AUTH", "APPROVED",
        f"Face distance={distance:.3f}", name,
    )
    return f"✅ FACE RECOGNIZED: {name}\nFace distance: {distance:.3f}"


def _events():
    rows = recent_events()
    if not rows:
        return [["—", "—", "—", "No events recorded"]]
    return [
        [row["created_at"], row["driver_name"] or "Unknown", row["event_type"],
         f'{row["status"]}: {row["details"] or ""}']
        for row in rows
    ]


def build_interface():
    initialize_database()
    with gr.Blocks(title="AI Face Recognition") as app:
        gr.Markdown(
            "# AI Vehicle Driver Face Recognition\n"
            "Camera-based face recognition with local registration, event history, "
            "and Telegram alerts for unrecognized faces."
        )
        with gr.Tab("Register driver"):
            name = gr.Textbox(label="Driver name")
            face = gr.Image(
                label="Capture face photo", sources=["webcam", "upload"], type="numpy"
            )
            button = gr.Button("Register face", variant="primary")
            result = gr.Textbox(label="Registration result")
            button.click(_enroll, [name, face], result)

        with gr.Tab("Verify driver"):
            live = gr.Image(
                label="Capture live face", sources=["webcam"], type="numpy"
            )
            verify_button = gr.Button("Recognize face", variant="primary")
            verify_result = gr.Textbox(label="Result", lines=4)
            verify_button.click(_verify, [live], verify_result)
            gr.Markdown(
                "Capture a clear face image using the webcam, then click "
                "**Recognize face**."
            )

        with gr.Tab("History"):
            table = gr.Dataframe(
                headers=["Timestamp (UTC)", "Driver", "Event", "Result / details"],
                interactive=False,
            )
            refresh = gr.Button("Refresh history")
            refresh.click(_events, outputs=table)

        gr.Markdown(
            "**Prototype only:** no vehicle or ignition integration. "
            "Face recognition can be fooled by photos or videos; this prototype "
            "does not provide reliable liveness detection and is not production-grade."
        )
    return app
