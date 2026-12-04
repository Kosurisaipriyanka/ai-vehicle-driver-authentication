# AI Vehicle Driver Face Recognition

A local, software-only prototype for camera-based driver face recognition. Drivers can register a face image, verify through a webcam, and review authentication history. Unrecognized faces are saved locally and can trigger a Telegram photo alert.

> **Safety:** This is a research/demo prototype only. It does not connect to a vehicle, ignition, immobilizer, or CAN bus. Do not use it as the sole security mechanism for a real vehicle.

## Requirements
- Python 3.10 or 3.11 recommended
- Webcam

## Install
```bash
git clone https://github.com/Kosurisaipriyanka/ai-vehicle-driver-authentication.git
cd ai-vehicle-driver-authentication
python -m venv .venv
```
Activate: Windows PowerShell `.venv\\Scripts\\Activate.ps1`; macOS/Linux `source .venv/bin/activate`.

```bash
pip install -r requirements.txt
cp .env.example .env
```
On Windows, copy `.env.example` to `.env` manually or run `Copy-Item .env.example .env`.

## Telegram alerts
Create a bot with Telegram @BotFather, obtain your chat ID, and put both values in `.env`. Never commit or share `.env`. Telegram requires internet; face processing and event storage are local.

## Run
```bash
python app.py
```
Open the local Gradio URL printed in the terminal. Register a driver with a clear face photo, then use the Verify Driver tab to recognize the face.

## Tests
```bash
pytest -q
```

## Important limitations
Face embeddings use FaceNet from `facenet-pytorch` (pretrained weights may download on first run). This prototype does not include reliable liveness detection and may be vulnerable to printed photos or replayed videos. Calibrate the face-distance threshold with genuine and unknown-person samples. Obtain consent before collecting biometric data, keep the local database private, and remember that Telegram photos leave your computer.
