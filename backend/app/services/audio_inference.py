"""Audio dialect inference.

Engines (requested one first, then the other):
  * mfcc     - 40 MFCC + deltas (mean/std pooled) -> RandomForest / MLP, averaged over 5 s chunks
  * wav2vec2 - fine-tuned facebook/wav2vec2-large-xlsr-53 classification head, averaged over chunks
Optional Whisper transcript (faster-whisper if installed, else transformers openai/whisper-small).
With no trained model: heuristic_demo mode that runs the text heuristic on the transcript.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from .preprocessing import (LABELS, MODELS_DIR, TARGET_SR, load_audio_bytes, mfcc_features,
                            prepare_chunks, waveform_peaks)
from .text_inference import assess_uncertainty, heuristic_predict, probs_dict

logger = logging.getLogger(__name__)

MFCC_PATH = MODELS_DIR / "audio_mfcc.joblib"
W2V_DIR = MODELS_DIR / "wav2vec2"
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "openai/whisper-small")
FASTER_WHISPER_MODEL = os.getenv("FASTER_WHISPER_MODEL", "small")
_IDX = {lab: i for i, lab in enumerate(LABELS)}


class AudioInferenceService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[str, object] = {}
        self._failed: set = set()
        self._asr = None
        self._asr_tried = False

    @staticmethod
    def is_trained(name: str) -> bool:
        if name == "mfcc":
            return MFCC_PATH.exists()
        if name == "wav2vec2":
            return (W2V_DIR / "config.json").exists()
        return False

    def _ensure(self, name: str):
        with self._lock:
            if name in self._cache:
                return self._cache[name]
            if name in self._failed or not self.is_trained(name):
                return None
            try:
                obj = self._load_mfcc() if name == "mfcc" else self._load_w2v()
            except Exception:  # noqa: BLE001
                logger.exception("Failed to load audio model %s", name)
                self._failed.add(name)
                return None
            self._cache[name] = obj
            return obj

    @staticmethod
    def _load_mfcc():
        import joblib

        return joblib.load(MFCC_PATH)

    @staticmethod
    def _load_w2v():
        import torch
        from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        fe = Wav2Vec2FeatureExtractor.from_pretrained(W2V_DIR)
        model = AutoModelForAudioClassification.from_pretrained(W2V_DIR).to(device).eval()
        return {"fe": fe, "model": model, "device": device}

    # ------------------------------------------------------------------ engines
    @staticmethod
    def _predict_mfcc(bundle, chunks: List[np.ndarray]) -> np.ndarray:
        X = np.stack([mfcc_features(c) for c in chunks])
        proba = bundle["model"].predict_proba(X).mean(axis=0)
        probs = np.zeros(len(LABELS))
        for cls, p in zip(bundle["classes"], proba):
            probs[_IDX[cls]] = p
        return probs

    @staticmethod
    def _predict_w2v(bundle, chunks: List[np.ndarray]) -> np.ndarray:
        import torch

        fe, model, device = bundle["fe"], bundle["model"], bundle["device"]
        all_probs = []
        for i in range(0, len(chunks), 8):
            feats = fe(chunks[i:i + 8], sampling_rate=TARGET_SR, return_tensors="pt", padding=True,
                       return_attention_mask=True)
            with torch.no_grad():
                logits = model(**{k: v.to(device) for k, v in feats.items()}).logits
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        mean = np.concatenate(all_probs).mean(axis=0)
        probs = np.zeros(len(LABELS))
        for i, p in enumerate(mean):
            probs[_IDX[model.config.id2label[i]]] = p
        return probs

    # ------------------------------------------------------------------ whisper
    def _load_asr(self):
        if os.getenv("ENABLE_WHISPER", "1") == "0":
            return None
        try:
            from faster_whisper import WhisperModel

            return ("fw", WhisperModel(FASTER_WHISPER_MODEL, device="auto", compute_type="int8"))
        except Exception:  # noqa: BLE001  (not installed or failed -> transformers)
            pass
        try:
            import torch
            from transformers import pipeline

            asr = pipeline("automatic-speech-recognition", model=WHISPER_MODEL,
                           device=0 if torch.cuda.is_available() else -1)
            return ("hf", asr)
        except Exception:  # noqa: BLE001
            logger.exception("Whisper unavailable; transcripts disabled")
            return None

    def transcribe(self, y: np.ndarray) -> Optional[str]:
        with self._lock:
            if not self._asr_tried:
                self._asr = self._load_asr()
                self._asr_tried = True
        if self._asr is None:
            return None
        kind, asr = self._asr
        try:
            if kind == "fw":
                segments, _ = asr.transcribe(y, language="ar", beam_size=1)
                return " ".join(s.text.strip() for s in segments).strip() or None
            out = asr({"raw": y, "sampling_rate": TARGET_SR}, chunk_length_s=30,
                      generate_kwargs={"language": "arabic", "task": "transcribe"})
            return (out.get("text") or "").strip() or None
        except Exception:  # noqa: BLE001
            logger.exception("Transcription failed")
            return None

    # ------------------------------------------------------------------ public
    def predict(self, data: bytes, filename: str = "", model_type: str = "wav2vec2",
                transcribe: bool = True) -> dict:
        t0 = time.perf_counter()
        y = load_audio_bytes(data, filename)
        duration = y.size / TARGET_SR
        if duration < 0.3:
            raise ValueError("Audio is shorter than 0.3 seconds.")
        peaks = waveform_peaks(y)
        chunks = prepare_chunks(y)
        transcript = self.transcribe(y) if transcribe else None

        order = [model_type] + [m for m in ("wav2vec2", "mfcc") if m != model_type]
        used, note, mode, probs = "heuristic", None, "heuristic_demo", None
        for name in order:
            bundle = self._ensure(name)
            if bundle is None:
                continue
            probs = (self._predict_mfcc if name == "mfcc" else self._predict_w2v)(bundle, chunks)
            used, mode = name, "trained"
            if name != model_type:
                note = f"'{model_type}' is not trained (or failed to load); answered with '{name}'."
            break
        if probs is None:
            if transcript:
                probs, _ = heuristic_predict(transcript)
                note = ("No trained audio model; probabilities come from the text heuristic applied to the "
                        "Whisper transcript (demo only).")
            else:
                probs = np.full(len(LABELS), 1 / len(LABELS))
                note = ("No trained audio model and no transcript, so the output is uniform. Train "
                        "an audio model or enable Whisper.")
        prob_map = probs_dict(probs)
        is_uncertain, uncertainty_reason = assess_uncertainty(prob_map)
        return {
            "predicted_dialect": LABELS[int(np.argmax(probs))],
            "probabilities": prob_map,
            "is_uncertain": is_uncertain,
            "uncertainty_reason": uncertainty_reason,
            "model_used": used,
            "mode": mode,
            "duration_sec": round(duration, 2),
            "num_chunks": len(chunks),
            "waveform_peaks": peaks,
            "transcript": transcript,
            "inference_ms": int((time.perf_counter() - t0) * 1000),
            "note": note,
        }


audio_service = AudioInferenceService()
