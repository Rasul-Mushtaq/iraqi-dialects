"""Text dialect inference.

Engines (tried in the order requested, falling back to the other one):
  * svm      - word(1,2)+char_wb(2,5) TF-IDF -> calibrated LinearSVC; token weights from SVM coefficients
  * marbert  - fine-tuned UBC-NLP/MARBERTv2; token weights from gradient x input on the embeddings
If neither is trained, a lexicon + phonology heuristic answers with mode="heuristic_demo".
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .preprocessing import LABELS, MODELS_DIR, normalize_text, tokenize

logger = logging.getLogger(__name__)

SVM_PATH = MODELS_DIR / "text_svm.joblib"
MARBERT_DIR = MODELS_DIR / "marbert"

# Illustrative regional markers (weights are hand-set; this is a demo fallback, not a classifier).
_RAW_LEXICON: Dict[str, Dict[str, float]] = {
    "Baghdadi": {
        "شنو": 1.2, "هسه": 1.0, "هسهه": 1.0, "شكو": 0.8, "ماكو": 0.6, "اكو": 0.5, "هواية": 0.7,
        "دا": 0.6, "ديروح": 1.0, "اريد": 0.6, "لعد": 1.0, "يمعود": 1.2, "اغاتي": 1.2,
        "شلونك": 0.4, "گاعد": 0.6, "باچر": 0.7, "وكت": 0.6, "اروح": 0.3,
    },
    "Southern": {
        "چا": 1.2, "يمه": 1.0, "شبيك": 0.9, "ضايج": 1.0, "هلبت": 1.2, "ويانه": 0.8,
        "عيوني": 0.5, "شنهو": 1.0, "اشچان": 1.0, "خوما": 1.0, "احنه": 0.6, "البارحة": 0.4,
    },
    "Northern": {
        "ايش": 1.3, "قلتو": 1.5, "رحتو": 1.4, "شفتو": 1.2, "كنتو": 1.2, "اكلتو": 1.0,
        "لقيتو": 1.2, "هيكي": 1.0, "كتيغ": 1.3, "قال": 0.5,
    },
}
LEXICON = {lab: {normalize_text(w): v for w, v in words.items()} for lab, words in _RAW_LEXICON.items()}
_IDX = {lab: i for i, lab in enumerate(LABELS)}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def probs_dict(vec, labels: Sequence[str] = LABELS) -> Dict[str, float]:
    return {lab: round(float(vec[i]), 4) for i, lab in enumerate(labels)}


def assess_uncertainty(probabilities: Dict[str, float]) -> Tuple[bool, Optional[str]]:
    """Flag predictions where top confidence < 0.50 or top-1 minus top-2 margin < 0.12."""
    if not probabilities:
        return True, "low_confidence"
    vals = sorted((float(v) for v in probabilities.values()), reverse=True)
    confidence = vals[0]
    margin = vals[0] - vals[1] if len(vals) >= 2 else vals[0]
    if confidence < 0.50:
        return True, "low_confidence"
    if margin < 0.12:
        return True, "close_regions"
    return False, None


def _attributions(tokens: List[str], scores: np.ndarray) -> List[dict]:
    scores = np.clip(np.asarray(scores, dtype=float), 0, None)
    top = float(scores.max()) if scores.size else 0.0
    top = top or 1.0
    return [{"token": t, "weight": round(float(s) / top, 4)} for t, s in zip(tokens, scores)]


def heuristic_predict(text: str) -> Tuple[np.ndarray, List[dict]]:
    norm = normalize_text(text)
    tokens = tokenize(norm)
    has_g = "گ" in norm
    per_token = np.zeros((len(tokens), len(LABELS)))
    for k, tok in enumerate(tokens):
        s = per_token[k]
        for lab in LABELS:
            s[_IDX[lab]] += LEXICON.get(lab, {}).get(tok, 0.0)
        if s[_IDX["Northern"]] == 0 and len(tok) >= 4 and tok.endswith("تو"):
            s[_IDX["Northern"]] += 0.45          # Moslawi 1sg perfect -tu (qeltu)
        if "ق" in tok and not has_g:
            s[_IDX["Northern"]] += 0.3           # /q/ retained as [q]
        if "گ" in tok:
            s[[_IDX["Baghdadi"], _IDX["Southern"], ]] += 0.2   # /q/ -> [g] (gelet)
        if "چ" in tok:
            s[[_IDX["Baghdadi"], _IDX["Southern"]]] += 0.2                  # /k/ -> [tʃ]
            s[_IDX["Southern"]] += 0.1
    total = per_token.sum(axis=0) if len(tokens) else np.zeros(len(LABELS))
    probs = np.full(len(LABELS), 1 / len(LABELS)) if total.sum() == 0 else _softmax(total * 0.8)
    cls = int(probs.argmax())
    return probs, _attributions(tokens, per_token[:, cls] if len(tokens) else [])


class TextInferenceService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[str, object] = {}
        self._failed: set = set()

    # ------------------------------------------------------------------ availability
    @staticmethod
    def is_trained(name: str) -> bool:
        if name == "svm":
            return SVM_PATH.exists()
        if name == "marbert":
            return (MARBERT_DIR / "config.json").exists()
        return False

    def _ensure(self, name: str):
        with self._lock:
            if name in self._cache:
                return self._cache[name]
            if name in self._failed or not self.is_trained(name):
                return None
            try:
                obj = self._load_svm() if name == "svm" else self._load_marbert()
            except Exception:  # noqa: BLE001
                logger.exception("Failed to load text model %s", name)
                self._failed.add(name)
                return None
            self._cache[name] = obj
            logger.info("Loaded text model: %s", name)
            return obj

    @staticmethod
    def _load_svm():
        import joblib

        return joblib.load(SVM_PATH)

    @staticmethod
    def _load_marbert():
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(MARBERT_DIR, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(MARBERT_DIR).to(device).eval()
        return {"tokenizer": tok, "model": model, "device": device}

    def active_labels(self) -> List[str]:
        """Return class labels of the active trained text model, or default LABELS."""
        if self.is_trained("marbert"):
            try:
                cfg = json.loads((MARBERT_DIR / "config.json").read_text(encoding="utf-8"))
                id2label = cfg.get("id2label") or {}
                if id2label:
                    return [id2label[str(k)] for k in sorted((int(i) for i in id2label))]
            except Exception:  # noqa: BLE001
                pass
        if self.is_trained("svm"):
            if "svm" in self._cache:
                b = self._cache["svm"]
                return list(b.get("labels") or b.get("classes") or LABELS)
            metrics_path = MODELS_DIR / "reports" / "text_svm_metrics.json"
            if metrics_path.exists():
                try:
                    m = json.loads(metrics_path.read_text(encoding="utf-8"))
                    if m.get("labels"):
                        return list(m["labels"])
                except Exception:  # noqa: BLE001
                    pass
            bundle = self._ensure("svm")
            if bundle is not None:
                return list(bundle.get("labels") or bundle.get("classes") or LABELS)
        return list(LABELS)

    # ------------------------------------------------------------------ engines
    @staticmethod
    def _predict_svm(bundle, norm: str):
        pipe = bundle["pipeline"]
        labels = list(bundle.get("labels") or bundle.get("classes") or LABELS)
        idx_map = {lab: i for i, lab in enumerate(labels)}
        proba = pipe.predict_proba([norm])[0]
        probs = np.zeros(len(labels))
        for cls, p in zip(pipe.classes_, proba):
            if cls in idx_map:
                probs[idx_map[cls]] = p
        if probs.sum() > 0:
            probs /= probs.sum()
        pred = labels[int(probs.argmax())]
        tokens = tokenize(norm)
        if not tokens or pred not in bundle["classes"]:
            return labels, probs, []
        features = pipe.named_steps["features"]
        row = bundle["coef"][bundle["classes"].index(pred)]
        contrib = np.asarray(features.transform(tokens) @ row).ravel()  # each token scored as its own doc
        return labels, probs, _attributions(tokens, contrib)

    @staticmethod
    def _predict_marbert(bundle, norm: str):
        import torch

        tok, model, device = bundle["tokenizer"], bundle["model"], bundle["device"]
        enc = tok(norm, return_tensors="pt", truncation=True, max_length=128)
        word_ids = enc.word_ids(0)
        inputs = {k: v.to(device) for k, v in enc.items()}
        embeds = model.get_input_embeddings()(inputs["input_ids"]).detach().requires_grad_(True)
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids",)}
        out = model(inputs_embeds=embeds, **extra)
        logits = out.logits[0]
        probs_t = torch.softmax(logits, dim=-1)
        cls = int(probs_t.argmax())
        model.zero_grad(set_to_none=True)
        logits[cls].backward()
        scores = (embeds.grad[0] * embeds[0]).sum(dim=-1).abs().detach().cpu().numpy()

        id2label = model.config.id2label
        labels = [id2label[i] for i in sorted(id2label)]
        idx_map = {lab: i for i, lab in enumerate(labels)}
        probs = np.zeros(len(labels))
        for i, p in enumerate(probs_t.detach().cpu().numpy()):
            lab = id2label[i]
            if lab in idx_map:
                probs[idx_map[lab]] = p
        if probs.sum() > 0:
            probs /= probs.sum()

        agg: Dict[int, float] = {}
        for pos, wid in enumerate(word_ids):
            if wid is not None:
                agg[wid] = agg.get(wid, 0.0) + float(scores[pos])
        words, vals = [], []
        for wid in sorted(agg):
            span = enc.word_to_chars(0, wid)
            words.append(norm[span.start:span.end])
            vals.append(agg[wid])
        return labels, probs, _attributions(words, np.array(vals))

    # ------------------------------------------------------------------ public
    def predict(self, text: str, model_type: str = "marbert") -> dict:
        t0 = time.perf_counter()
        norm = normalize_text(text)
        order = [model_type] + [m for m in ("marbert", "svm") if m != model_type]
        used, note, mode = "heuristic", None, "heuristic_demo"
        labels, probs, attrs = list(LABELS), None, None
        for name in order:
            bundle = self._ensure(name)
            if bundle is None:
                continue
            labels, probs, attrs = (self._predict_svm if name == "svm" else self._predict_marbert)(bundle, norm)
            used, mode = name, "trained"
            if name != model_type:
                note = f"'{model_type}' is not trained (or failed to load); answered with '{name}'."
            break
        if probs is None:
            probs, attrs = heuristic_predict(norm)
            note = ("No trained text model found in backend/models; this is the lexicon heuristic demo, "
                    "not a trained classifier.")
        prob_map = probs_dict(probs, labels=labels)
        is_uncertain, uncertainty_reason = assess_uncertainty(prob_map)
        return {
            "predicted_dialect": labels[int(np.argmax(probs))],
            "probabilities": prob_map,
            "is_uncertain": is_uncertain,
            "uncertainty_reason": uncertainty_reason,
            "token_attributions": attrs,
            "model_used": used,
            "mode": mode,
            "inference_ms": int((time.perf_counter() - t0) * 1000),
            "note": note,
        }

    def predict_batch(self, texts: List[str], model_type: str = "marbert") -> dict:
        t0 = time.perf_counter()
        results = []
        uncertain_count = 0
        last_used = "heuristic"
        last_mode = "heuristic_demo"
        for idx, raw_text in enumerate(texts):
            if len(raw_text) > 5000 or not normalize_text(raw_text):
                err = "Text exceeds 5000 characters." if len(raw_text) > 5000 else "Text is empty after normalisation."
                results.append({
                    "index": idx,
                    "text": raw_text[:200],
                    "predicted_dialect": None,
                    "probabilities": {},
                    "is_uncertain": False,
                    "uncertainty_reason": None,
                    "model_used": last_used,
                    "mode": last_mode,
                    "inference_ms": 0,
                    "note": None,
                    "error": err,
                })
                continue
            res = self.predict(raw_text, model_type=model_type)
            last_used = res["model_used"]
            last_mode = res["mode"]
            if res["is_uncertain"]:
                uncertain_count += 1
            results.append({
                "index": idx,
                "text": raw_text,
                "predicted_dialect": res["predicted_dialect"],
                "probabilities": res["probabilities"],
                "is_uncertain": res["is_uncertain"],
                "uncertainty_reason": res["uncertainty_reason"],
                "model_used": res["model_used"],
                "mode": res["mode"],
                "inference_ms": res["inference_ms"],
                "note": res["note"],
                "error": None,
            })
        return {
            "results": results,
            "total": len(results),
            "uncertain_count": uncertain_count,
            "model_used": last_used,
            "mode": last_mode,
            "total_inference_ms": int((time.perf_counter() - t0) * 1000),
        }


text_service = TextInferenceService()
