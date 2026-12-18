"""Metrics, report export and shared training helpers.

Report files (models/reports/<name>.*): metrics JSON, classification report, confusion matrix CSV + PNG.

CLI - evaluate a saved model on the held-out test split through the same code path the API uses:
    python -m ml.evaluate --task text  --model svm
    python -m ml.evaluate --task text  --model marbert
    python -m ml.evaluate --task audio --model mfcc
    python -m ml.evaluate --task audio --model wav2vec2
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from app.services.preprocessing import DATA_DIR, LABELS, MODELS_DIR

REPORTS_DIR = MODELS_DIR / "reports"


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = LABELS,
) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    present = [l for l in labels if l in set(y_true) | set(y_pred)]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "n": int(len(y_true)),
    }


def save_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    name: str,
    out_dir: Path = REPORTS_DIR,
    labels: Sequence[str] = LABELS,
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, confusion_matrix

    active_labels = list(labels)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(y_true, y_pred, labels=active_labels)
    metrics["labels"] = active_labels
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = classification_report(y_true, y_pred, labels=active_labels, zero_division=0)
    (out_dir / f"{name}_classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=active_labels)
    pd.DataFrame(cm, index=[f"true_{l}" for l in active_labels], columns=[f"pred_{l}" for l in active_labels]) \
        .to_csv(out_dir / f"{name}_confusion.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(active_labels)), active_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(active_labels)), active_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name}  macro-F1={metrics['macro_f1']:.3f}")
    for i in range(len(active_labels)):
        for j in range(len(active_labels)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_confusion.png", dpi=150)
    plt.close(fig)

    print(f"\n[{name}] " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in metrics.items()))
    print(report)
    return metrics


# ---------------------------------------------------------------- Hugging Face helpers
def hf_compute_metrics(eval_pred, labels: Sequence[str] = LABELS) -> Dict[str, float]:
    logits, label_ids = eval_pred
    preds = np.argmax(logits, axis=-1)
    active = list(labels)
    y_true = [active[int(i)] for i in label_ids if 0 <= int(i) < len(active)]
    y_pred = [active[int(p)] for i, p in zip(label_ids, preds) if 0 <= int(i) < len(active)]
    m = compute_metrics(y_true, y_pred, labels=active)
    return {"macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"], "accuracy": m["accuracy"]}


def class_weights(label_ids: Sequence[int], num_classes: Optional[int] = None) -> np.ndarray:
    """'balanced' weights supporting dynamic class counts; absent classes get weight 0."""
    arr = np.asarray(label_ids, dtype=int)
    inferred = int(arr.max()) + 1 if arr.size else len(LABELS)
    n_cls = max(num_classes or len(LABELS), inferred)
    counts = np.bincount(arr, minlength=n_cls).astype(float)
    present = (counts > 0).sum()
    w = np.zeros(n_cls)
    if present > 0:
        w[counts > 0] = counts.sum() / (present * counts[counts > 0])
    return w


def make_training_args(**kwargs):
    """TrainingArguments that works across transformers versions (eval_strategy vs evaluation_strategy)."""
    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in kwargs and "eval_strategy" not in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return TrainingArguments(**kwargs)


def build_weighted_trainer():
    """Trainer subclass with class-weighted cross-entropy (imported lazily so sklearn scripts skip torch)."""
    import torch
    from transformers import Trainer

    class WeightedTrainer(Trainer):
        def __init__(self, *args, class_weights=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._cw = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            weight = self._cw.to(outputs.logits.device) if self._cw is not None else None
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
            return (loss, outputs) if return_outputs else loss

    return WeightedTrainer


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["text", "audio"], required=True)
    ap.add_argument("--model", choices=["svm", "marbert", "mfcc", "wav2vec2"], required=True)
    ap.add_argument("--data", type=Path, default=None)
    args = ap.parse_args()

    if args.task == "text":
        from app.services.text_inference import text_service as svc

        if args.model not in ("svm", "marbert"):
            sys.exit("Text task supports --model svm|marbert")
        csv = args.data or DATA_DIR / "text.csv"
    else:
        from app.services.audio_inference import audio_service as svc

        if args.model not in ("mfcc", "wav2vec2"):
            sys.exit("Audio task supports --model mfcc|wav2vec2")
        csv = args.data or DATA_DIR / "audio.csv"

    if not svc.is_trained(args.model):
        sys.exit(f"Model '{args.model}' is not trained yet (nothing in {MODELS_DIR}).")
    df = pd.read_csv(csv)
    test = df[df["split"] == "test"]
    if test.empty:
        sys.exit(f"No test rows in {csv}. Run `python -m ml.data_loader` first.")

    y_true, y_pred = [], []
    for row in test.itertuples():
        if args.task == "text":
            res = svc.predict(row.text, args.model)
        else:
            path = Path(row.audio_path)
            if not path.exists():
                continue
            res = svc.predict(path.read_bytes(), path.name, args.model, transcribe=False)
        if res["model_used"] != args.model:
            sys.exit(f"Model '{args.model}' failed to load; check server logs.")
        y_true.append(row.label)
        y_pred.append(res["predicted_dialect"])
    active_labels = svc.active_labels() if hasattr(svc, "active_labels") else list(LABELS)
    save_report(y_true, y_pred, f"eval_{args.task}_{args.model}", labels=active_labels)


if __name__ == "__main__":
    main()
