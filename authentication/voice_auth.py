from pathlib import Path
import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
from config.settings import SAMPLE_RATE

def record_voice(duration=5, sample_rate=SAMPLE_RATE):
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    return audio.reshape(-1)

def _features(audio, sample_rate=SAMPLE_RATE):
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < sample_rate:
        raise ValueError("Voice sample is too short; record at least one second.")
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.005:
        raise ValueError("No clear voice detected.")
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=20)
    vector = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Could not extract voice features.")
    return vector / norm

def save_voice_template(audio, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE)
    return str(path)

def voice_similarity(live_audio, registered_audio_path):
    if not registered_audio_path or not Path(registered_audio_path).is_file():
        raise FileNotFoundError("Voice template missing; authentication denied.")
    reference, sr = sf.read(registered_audio_path, dtype="float32")
    if reference.ndim > 1:
        reference = reference.mean(axis=1)
    if sr != SAMPLE_RATE:
        reference = librosa.resample(reference, orig_sr=sr, target_sr=SAMPLE_RATE)
    first, second = _features(live_audio), _features(reference)
    return float(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)))
