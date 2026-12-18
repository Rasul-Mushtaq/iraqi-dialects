"""Audio dialect inference.

Engines (requested one first, then the other):
  * mfcc     - 40 MFCC + deltas (mean/std pooled) -> RandomForest / MLP, averaged over 5 s chunks
  * wav2vec2 - fine-tuned facebook/wav2vec2-large-xlsr-53 classification head, averaged over chunks
Optional Whisper transcript (faster-whisper if installed, else transformers openai/whisper-small).
With no trained model: heuristic_demo mode that runs the text heuristic on the transcript.

Supports dynamic label sets (e.g. 4th region trained with --extra-csv) rather than assuming static LABELS.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .lang_detect import detect_language
from .preprocessing import (LABELS, MODELS_DIR, TARGET_SR, load_audio_bytes, mfcc_features,
                            prepare_chunks, waveform_peaks)
from .text_inference import assess_uncertainty, heuristic_predict, probs_dict

logger = logging.getLogger(__name__)

MFCC_PATH = MODELS_DIR / "audio_mfcc.joblib"
W2V_DIR = MODELS_DIR / "wav2vec2"
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "openai/whisper-small")
FASTER_WHISPER_MODEL = os.getenv("FASTER_WHISPER_MODEL", "small")


class AudioInferenceService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._asr_call_lock = threading.Lock()
        self._cache: Dict[str, object] = {}
        self._failed: set = set()
        self._asr = None
        self._asr_tried = False
        self._asr_backend: Optional[str] = None
        self._asr_error: Optional[str] = None

    @staticmethod
    def is_trained(name: str) -> bool:
        if name == "mfcc":
            return MFCC_PATH.exists()
        if name == "wav2vec2":
            return (W2V_DIR / "config.json").exists()
        return False

    @staticmethod
    def whisper_configured() -> bool:
        if os.getenv("ENABLE_WHISPER", "1") == "0":
            return False
        if importlib.util.find_spec("faster_whisper") is not None:
            return True
        if importlib.util.find_spec("transformers") is not None:
            return True
        return False

    def asr_status(self) -> Dict[str, object]:
        if os.getenv("ENABLE_WHISPER", "1") == "0":
            return {"enabled": False, "backend": None, "loaded": False, "error": "ENABLE_WHISPER=0"}
        return {
            "enabled": self.whisper_configured(),
            "backend": self._asr_backend or (
                "faster-whisper" if importlib.util.find_spec("faster_whisper") is not None else "transformers"
            ),
            "loaded": self._asr is not None,
            "error": self._asr_error,
        }

    def active_labels(self) -> List[str]:
        """Return class labels of the active trained audio model, or default LABELS."""
        if self.is_trained("wav2vec2"):
            try:
                cfg = json.loads((W2V_DIR / "config.json").read_text(encoding="utf-8"))
                id2label = cfg.get("id2label") or {}
                if id2label:
                    return [id2label[str(k)] for k in sorted((int(i) for i in id2label))]
            except Exception:  # noqa: BLE001
                pass
        if self.is_trained("mfcc"):
            bundle = self._ensure("mfcc")
            if bundle is not None:
                return list(bundle.get("labels") or bundle.get("classes") or LABELS)
        return list(LABELS)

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
    def _predict_mfcc(bundle, chunks: List[np.ndarray]) -> Tuple[List[str], np.ndarray]:
        model = bundle["model"]
        bundle_classes = list(bundle.get("classes") or getattr(model, "classes_", []) or LABELS)
        labels = list(bundle.get("labels") or bundle_classes or LABELS)
        idx_map = {lab: i for i, lab in enumerate(labels)}
        X = np.stack([mfcc_features(c) for c in chunks])
        proba = model.predict_proba(X).mean(axis=0)
        probs = np.zeros(len(labels), dtype=float)
        model_classes = list(getattr(model, "classes_", bundle_classes))
        for cls, p in zip(model_classes, proba):
            if cls in idx_map:
                probs[idx_map[cls]] = float(p)
        if probs.sum() > 0:
            probs /= probs.sum()
        else:
            probs = np.full(len(labels), 1.0 / max(1, len(labels)))
        return labels, probs

    @staticmethod
    def _predict_w2v(bundle, chunks: List[np.ndarray]) -> Tuple[List[str], np.ndarray]:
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
        raw_id2label = getattr(model.config, "id2label", None) or {i: l for i, l in enumerate(LABELS)}
        id2label = {int(k): v for k, v in raw_id2label.items()}
        labels = [id2label[i] for i in sorted(id2label)]
        idx_map = {lab: i for i, lab in enumerate(labels)}
        probs = np.zeros(len(labels), dtype=float)
        for i, p in enumerate(mean):
            lab = id2label.get(i)
            if lab in idx_map:
                probs[idx_map[lab]] = float(p)
        if probs.sum() > 0:
            probs /= probs.sum()
        else:
            probs = np.full(len(labels), 1.0 / max(1, len(labels)))
        return labels, probs

    # ------------------------------------------------------------------ whisper
    def _load_asr(self):
        if os.getenv("ENABLE_WHISPER", "1") == "0":
            self._asr_error = "Whisper transcription disabled (ENABLE_WHISPER=0)."
            return None
        fw_err = None
        try:
            from faster_whisper import WhisperModel

            self._asr_backend = "faster-whisper"
            return ("fw", WhisperModel(FASTER_WHISPER_MODEL, device="auto", compute_type="int8"))
        except Exception as exc:  # noqa: BLE001
            fw_err = str(exc)
        try:
            import torch
            from transformers import pipeline

            self._asr_backend = "transformers-whisper"
            asr = pipeline("automatic-speech-recognition", model=WHISPER_MODEL,
                           device=0 if torch.cuda.is_available() else -1)
            return ("hf", asr)
        except Exception as exc:  # noqa: BLE001
            self._asr_error = f"faster-whisper unavailable ({fw_err}); transformers Whisper failed ({exc})."
            logger.exception("Whisper unavailable; transcripts disabled")
            return None

    def transcribe(self, y: np.ndarray, language_hint: Optional[str] = "ar") -> Optional[str]:
        text, _ = self.transcribe_with_meta(y, language_hint=language_hint)
        return text

    def transcribe_with_meta(
        self, y: np.ndarray, language_hint: Optional[str] = "ar"
    ) -> Tuple[Optional[str], Dict[str, Optional[str]]]:
        """Thread-safe transcription returning (text, {backend, language, error})."""
        with self._lock:
            if not self._asr_tried:
                self._asr = self._load_asr()
                self._asr_tried = True
        if self._asr is None:
            return None, {"backend": None, "language": None, "error": self._asr_error or "Whisper unavailable."}
        kind, asr = self._asr
        detected_whisper_lang: Optional[str] = None
        try:
            with self._asr_call_lock:
                if kind == "fw":
                    kwargs = {"beam_size": 1}
                    if language_hint and language_hint != "auto":
                        kwargs["language"] = language_hint
                    segments, info = asr.transcribe(y, **kwargs)
                    detected_whisper_lang = getattr(info, "language", None)
                    text = " ".join(s.text.strip() for s in segments).strip() or None
                    return text, {"backend": "faster-whisper", "language": detected_whisper_lang, "error": None}
                gen_kwargs = {"task": "transcribe"}
                if language_hint and language_hint != "auto":
                    lang_map = {"ar": "arabic", "en": "english", "ckb": "persian", "kmr": "kurdish"}
                    if language_hint in lang_map:
                        gen_kwargs["language"] = lang_map[language_hint]
                out = asr({"raw": y, "sampling_rate": TARGET_SR}, chunk_length_s=30, generate_kwargs=gen_kwargs)
                text = (out.get("text") or "").strip() or None
                return text, {"backend": "transformers-whisper", "language": language_hint, "error": None}
        except Exception as exc:  # noqa: BLE001
            logger.exception("Transcription failed")
            return None, {"backend": self._asr_backend, "language": None, "error": str(exc)}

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
        transcript: Optional[str] = None
        asr_meta: Dict[str, Optional[str]] = {}
        if transcribe:
            transcript, asr_meta = self.transcribe_with_meta(y, language_hint="ar")

        det_lang: Optional[str] = detect_language(transcript)[0] if transcript else None

        order = [model_type] + [m for m in ("wav2vec2", "mfcc") if m != model_type]
        used, note, mode = "heuristic", None, "heuristic_demo"
        labels: List[str] = list(LABELS)
        probs: Optional[np.ndarray] = None
        for name in order:
            bundle = self._ensure(name)
            if bundle is None:
                continue
            labels, probs = (self._predict_mfcc if name == "mfcc" else self._predict_w2v)(bundle, chunks)
            used, mode = name, "trained"
            if name != model_type:
                note = f"'{model_type}' is not trained (or failed to load); answered with '{name}'."
            break
        if probs is None:
            if transcript:
                probs, _ = heuristic_predict(transcript)
                note = ("No trained audio model in backend/models; probabilities come from the text heuristic "
                        "applied to the Whisper transcript (demo only).")
            else:
                probs = np.full(len(labels), 1.0 / len(labels))
                whisper_reason = f" Whisper detail: {asr_meta['error']}" if asr_meta.get("error") else ""
                note = (
                    "No trained audio model in backend/models and no transcript available, so output is uniform "
                    f"(demo only).{whisper_reason}"
                )
        elif transcribe and not transcript and asr_meta.get("error"):
            note = f"{note} Transcript unavailable: {asr_meta['error']}" if note else f"Transcript unavailable: {asr_meta['error']}"

        prob_map = probs_dict(probs, labels=labels)
        is_uncertain, uncertainty_reason = assess_uncertainty(prob_map)
        return {
            "predicted_dialect": labels[int(np.argmax(probs))],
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
            "detected_language": det_lang,
        }


audio_service = AudioInferenceService()
