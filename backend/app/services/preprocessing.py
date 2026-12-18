"""Shared, dialect-safe preprocessing for Iraqi Arabic text and audio.

Text rules are deliberately conservative so regional signal survives:
  * Alef variants (أ إ آ ٱ) -> ا
  * strip tashkeel (diacritics) and tatweel (ـ)
  * collapse letter elongation to two characters (هسهههه -> هسهه)
  * NEVER touch the Iraqi letters چ گ پ ڤ, and keep Latin code-switching tokens.

Audio rules: decode whatever the browser sends (WebM/OGG/MP3/WAV/M4A), convert to
16 kHz mono float32, trim leading/trailing silence, cut into 5-second windows.
Used by both the API services and the training scripts so train/serve stay identical.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from typing import List

import numpy as np

LABELS: List[str] = ["Baghdadi", "Southern", "Northern"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

BACKEND_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.getenv("MODELS_DIR", BACKEND_DIR / "models"))
DATA_DIR = Path(os.getenv("DATA_DIR", BACKEND_DIR / "data"))

TARGET_SR = 16_000
CHUNK_SECONDS = 5.0
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_SECONDS)
MIN_TAIL_SECONDS = 1.5
IRAQI_LETTERS = frozenset("چگپڤ")

# ----------------------------------------------------------------------------- text
_ALEF = re.compile("[\u0622\u0623\u0625\u0671]")
_TASHKEEL = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_TATWEEL = re.compile("\u0640")
_ELONGATION = re.compile(r"([^\W\d_])\1{2,}")  # letters only, so numbers like 1000 survive
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_SPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+")


def normalize_text(text) -> str:
    """Dialect-preserving normalisation. Iraqi letters and English tokens are kept."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = text.replace("#", " ").replace("_", " ")
    text = _ALEF.sub("ا", text)
    text = _TASHKEEL.sub("", text)
    text = _TATWEEL.sub("", text)
    text = _ELONGATION.sub(r"\1\1", text)
    return _SPACE.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    """Whitespace/punctuation tokenizer on already-normalised text."""
    return _TOKEN.findall(text or "")


# ----------------------------------------------------------------------------- audio
class AudioDecodeError(RuntimeError):
    """Raised when no backend could decode the uploaded audio."""


def resample_to_16k(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if int(sr) == TARGET_SR:
        return y
    import librosa

    return librosa.resample(y, orig_sr=int(sr), target_sr=TARGET_SR).astype(np.float32)


def _finish(y: np.ndarray) -> np.ndarray:
    y = np.nan_to_num(np.asarray(y, dtype=np.float32).reshape(-1))
    peak = float(np.abs(y).max()) if y.size else 0.0
    if peak > 1.0:
        y = y / peak
    return y


def load_audio_bytes(data: bytes, filename: str = "") -> np.ndarray:
    """Decode any common audio container into 16 kHz mono float32.

    Order: soundfile (wav/flac/ogg) -> ffmpeg (webm/opus/mp3/m4a) -> torchaudio -> librosa.
    """
    if not data:
        raise AudioDecodeError("Empty audio payload.")
    errors: List[str] = []

    try:
        import soundfile as sf

        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return _finish(resample_to_16k(y.mean(axis=1), sr))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"soundfile: {exc}")

    suffix = Path(filename).suffix or ".bin"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"input{suffix}"
        src.write_bytes(data)

        if shutil.which("ffmpeg"):
            try:
                proc = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src),
                     "-ac", "1", "-ar", str(TARGET_SR), "-f", "f32le", "pipe:1"],
                    capture_output=True, check=True, timeout=120,
                )
                y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
                if y.size:
                    return _finish(y)
                errors.append("ffmpeg: no samples decoded")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"ffmpeg: {exc}")
        else:
            errors.append("ffmpeg: not installed")

        try:
            import torchaudio

            wav, sr = torchaudio.load(str(src))
            return _finish(resample_to_16k(wav.mean(dim=0).numpy(), sr))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"torchaudio: {exc}")

        try:
            import librosa

            y, _ = librosa.load(str(src), sr=TARGET_SR, mono=True)
            return _finish(y)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"librosa: {exc}")

    raise AudioDecodeError(
        "Could not decode audio. Install ffmpeg for WebM/OGG/MP3 support. Details: " + " | ".join(errors)
    )


def load_audio_file(path) -> np.ndarray:
    path = Path(path)
    return load_audio_bytes(path.read_bytes(), path.name)


def trim_silence(y: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    if y.size < int(0.2 * TARGET_SR):
        return y
    import librosa

    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed if trimmed.size >= int(0.3 * TARGET_SR) else y


def chunk_waveform(y: np.ndarray) -> List[np.ndarray]:
    """Split into 5 s windows; pad the last one, drop tails shorter than 1.5 s."""
    y = np.asarray(y, dtype=np.float32)
    if y.size <= CHUNK_SAMPLES:
        return [np.pad(y, (0, CHUNK_SAMPLES - y.size))]
    chunks: List[np.ndarray] = []
    for start in range(0, y.size, CHUNK_SAMPLES):
        seg = y[start:start + CHUNK_SAMPLES]
        if seg.size < CHUNK_SAMPLES:
            if seg.size < MIN_TAIL_SECONDS * TARGET_SR:
                break
            seg = np.pad(seg, (0, CHUNK_SAMPLES - seg.size))
        chunks.append(seg.astype(np.float32))
    return chunks


def prepare_chunks(y: np.ndarray) -> List[np.ndarray]:
    return chunk_waveform(trim_silence(y))


def waveform_peaks(y: np.ndarray, n_bins: int = 120) -> List[float]:
    if y.size == 0:
        return [0.0] * n_bins
    edges = np.linspace(0, y.size, n_bins + 1, dtype=int)
    peaks = [float(np.abs(y[a:b]).max()) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])]
    top = max(peaks) or 1.0
    return [round(p / top, 4) for p in peaks]


def mfcc_features(y: np.ndarray, sr: int = TARGET_SR, n_mfcc: int = 40) -> np.ndarray:
    """40 MFCC + delta + delta-delta, pooled by mean and std -> 240-dim vector."""
    import librosa

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=400, hop_length=160)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats = np.concatenate([mfcc, d1, d2], axis=0)
    return np.concatenate([feats.mean(axis=1), feats.std(axis=1)]).astype(np.float32)
