# AI Vehicle Driver Authentication

A local, software-only prototype for two-factor driver verification: webcam face recognition followed by mandatory voice verification. Failed/unknown attempts are recorded in SQLite and can send a Telegram photo alert.

> **Safety:** This is a research/demo prototype only. It does not connect to a vehicle, ignition, immobilizer, or CAN bus. Do not use it as the sole security mechanism for a real vehicle.

## Requirements
- Python 3.10 or 3.11 recommended
- Webcam and microphone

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

## Telegram
Create a bot with Telegram @BotFather, obtain your chat ID, and put both values in `.env`. Never commit or share `.env`. Telegram requires internet; camera processing and event storage are local.

## Run
```bash
python app.py
```
Open the local Gradio URL printed in the terminal. Register a driver with both a face photo and voice sample before attempting verification. Authentication always requires both factors; a missing voice template is a denial.

## Tests
```bash
pytest -q
```

## Important limitations
Face embeddings use FaceNet from `facenet-pytorch` (pretrained weights may download on first run). Voice verification now uses SpeechBrain's ECAPA-TDNN speaker embeddings, replacing the earlier MFCC-statistics comparison. The model downloads on first use and runs on CPU in this prototype. The configured cosine threshold is only an initial starting point; calibrate it with multiple genuine and different-speaker recordings in your environment. A fixed spoken phrase can still be replayed, so this is not robust anti-spoofing or production-grade authentication. Obtain consent before collecting biometric data, keep the local database private, and remember that Telegram photos leave your computer.
