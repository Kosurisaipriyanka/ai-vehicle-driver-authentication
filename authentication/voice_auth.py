from pathlib import Path
import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
from config.settings import SAMPLE_RATE


def _normalize_audio_input(audio, default_sample_rate=SAMPLE_RATE):
    """Accept either a NumPy waveform or Gradio's (sample_rate, waveform) tuple."""
    sample_rate = default_sample_rate
    waveform = audio
    if isinstance(audio, tuple) and len(audio) == 2:
        sample_rate, waveform = audio
    if waveform is None:
        raise ValueError("No voice recording was provided.")
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 2:
        # Gradio commonly supplies samples x channels; convert to mono.
        waveform = waveform.mean(axis=1) if waveform.shape[1] <= 8 else waveform.mean(axis=0)
    waveform = waveform.reshape(-1)
    if int(sample_rate) != SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=int(sample_rate), target_sr=SAMPLE_RATE)
    return waveform.astype(np.float32)


def record_voice(duration=5, sample_rate=SAMPLE_RATE):
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate,
                   channels=1, dtype="float32")
    sd.wait()
    return audio.reshape(-1)


def _features(audio, sample_rate=SAMPLE_RATE):
    audio = _normalize_audio_input(audio, sample_rate)
    if audio.size < sample_rate:
        raise ValueError("Voice sample is too short; record at least one second.")
    if not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < 0.005:
        raise ValueError("No clear voice detected.")
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=20)
    vector = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Could not extract voice features.")
    return vector / norm


def save_voice_template(audio, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    waveform = _normalize_audio_input(audio)
    if waveform.size < SAMPLE_RATE:
        raise ValueError("Voice sample is too short; record at least one second.")
    sf.write(path, waveform, SAMPLE_RATE)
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
