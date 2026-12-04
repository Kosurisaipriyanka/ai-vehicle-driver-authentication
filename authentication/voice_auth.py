from pathlib import Path

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier

from config.settings import SAMPLE_RATE

_speaker_model = None


def _normalize_audio_input(audio, default_sample_rate=SAMPLE_RATE):
    """Accept a waveform or Gradio's (sample_rate, waveform) tuple."""
    sample_rate = default_sample_rate
    waveform = audio
    if isinstance(audio, tuple) and len(audio) == 2:
        sample_rate, waveform = audio
    if waveform is None:
        raise ValueError("No voice recording was provided.")

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 2:
        # Gradio usually supplies samples x channels.
        waveform = waveform.mean(axis=1) if waveform.shape[1] <= 8 else waveform.mean(axis=0)
    waveform = waveform.reshape(-1)

    if not np.isfinite(waveform).all():
        raise ValueError("The recording contains invalid audio values.")
    if int(sample_rate) != SAMPLE_RATE:
        waveform = librosa.resample(
            waveform, orig_sr=int(sample_rate), target_sr=SAMPLE_RATE
        )
    return waveform.astype(np.float32)


def _get_speaker_model():
    """Load the pretrained ECAPA-TDNN model once and run it on CPU."""
    global _speaker_model
    if _speaker_model is None:
        model_dir = Path(__file__).resolve().parents[1] / "data" / "pretrained_models" / "spkrec-ecapa-voxceleb"
        model_dir.mkdir(parents=True, exist_ok=True)
        _speaker_model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(model_dir),
            run_opts={"device": "cpu"},
        )
    return _speaker_model


def record_voice(duration=5, sample_rate=SAMPLE_RATE):
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return audio.reshape(-1)


def _speaker_embedding(audio):
    waveform = _normalize_audio_input(audio)
    if waveform.size < SAMPLE_RATE:
        raise ValueError("Voice sample is too short; record at least one second.")
    if float(np.max(np.abs(waveform))) < 0.005:
        raise ValueError("No clear voice detected.")

    signal = torch.from_numpy(waveform).unsqueeze(0)
    model = _get_speaker_model()
    with torch.no_grad():
        embedding = model.encode_batch(signal)
    vector = embedding.squeeze().detach().cpu().numpy().astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm == 0 or not np.isfinite(vector).all():
        raise ValueError("Could not extract a valid speaker embedding.")
    return vector / norm


def save_voice_template(audio, path):
    """Store the original enrollment audio; embeddings are generated at comparison time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    waveform = _normalize_audio_input(audio)
    if waveform.size < SAMPLE_RATE:
        raise ValueError("Voice sample is too short; record at least one second.")
    if float(np.max(np.abs(waveform))) < 0.005:
        raise ValueError("No clear voice detected.")
    sf.write(path, waveform, SAMPLE_RATE)
    return str(path)


def voice_similarity(live_audio, registered_audio_path):
    """Return cosine similarity between ECAPA-TDNN speaker embeddings."""
    if not registered_audio_path or not Path(registered_audio_path).is_file():
        raise FileNotFoundError("Voice template missing; authentication denied.")

    reference, sample_rate = sf.read(registered_audio_path, dtype="float32")
    if reference.ndim > 1:
        reference = reference.mean(axis=1)
    reference_audio = (sample_rate, reference)

    live_embedding = _speaker_embedding(live_audio)
    reference_embedding = _speaker_embedding(reference_audio)
    return float(np.dot(live_embedding, reference_embedding))
