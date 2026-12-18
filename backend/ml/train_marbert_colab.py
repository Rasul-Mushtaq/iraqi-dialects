"""Self-contained MARBERTv2 fine-tuning script for Google Colab (T4 GPU).

Colab quickstart (upload `regional_iraqi.csv` and `train_marbert_colab.py` to `/content/`):
  1. !pip install -q transformers datasets accelerate scikit-learn torch pandas numpy
  2. !python train_marbert_colab.py --data regional_iraqi.csv --out models/marbert --epochs 5 --batch-size 32
  3. !zip -r marbert_weights.zip models/marbert && python -c "from google.colab import files; files.download('marbert_weights.zip')"

Unzip `marbert_weights.zip` locally so `backend/models/marbert/config.json` exists;
`TextInferenceService` will detect and load it automatically on the next request.
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

LABELS: List[str] = ["Baghdadi", "Southern", "Northern"]
LABEL2ID: Dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: Dict[int, str] = {i: label for i, label in enumerate(LABELS)}

# Dialect-safe Arabic normalization (matches backend/app/services/preprocessing.py)
_ALEF = re.compile("[\u0622\u0623\u0625\u0671]")
_TASHKEEL = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_TATWEEL = re.compile("\u0640")
_ELONGATION = re.compile(r"([^\W\d_])\1{2,}")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_SPACE = re.compile(r"\s+")


def normalize_text(text) -> str:
    """Dialect-preserving normalization: keeps Iraqi letters (چ گ پ ڤ) and Latin tokens."""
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


def compute_class_weights(label_ids: Sequence[int], num_classes: int) -> np.ndarray:
    counts = np.bincount(np.asarray(label_ids, dtype=int), minlength=num_classes).astype(float)
    present = (counts > 0).sum()
    weights = np.zeros(num_classes, dtype=float)
    if present > 0:
        weights[counts > 0] = counts.sum() / (present * counts[counts > 0])
    return weights


def make_training_args(**kwargs):
    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in kwargs and "eval_strategy" not in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return TrainingArguments(**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("regional_iraqi.csv"))
    ap.add_argument("--base-model", default="UBC-NLP/MARBERTv2")
    ap.add_argument("--out", type=Path, default=Path("models/marbert"))
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.data.exists():
        sys.exit(f"Dataset not found: {args.data}")

    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        set_seed,
    )

    set_seed(args.seed)
    df = pd.read_csv(args.data)
    df = df[df["text"].notna() & df["label"].notna()].copy()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"] != ""].copy()
    df["text"] = df["text"].map(normalize_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    present = set(df["label"].unique())
    active_labels = [l for l in LABELS if l in present] + sorted(present - set(LABELS))
    label2id = {l: i for i, l in enumerate(active_labels)}
    id2label = {i: l for i, l in enumerate(active_labels)}
    df["label_id"] = df["label"].map(label2id)

    if "split" not in df.columns:
        sys.exit(f"{args.data} must include a 'split' column ('train', 'val', 'test').")

    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    if val.empty:
        val = train.sample(frac=0.1, random_state=args.seed)
        train = train.drop(val.index).reset_index(drop=True)
        val = val.reset_index(drop=True)

    weights = compute_class_weights(train["label_id"], num_classes=len(active_labels))
    print(f"Device: {'cuda (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'cpu'}")
    print(f"Labels: {active_labels}")
    print(f"Splits: train={len(train)} val={len(val)} test={len(test)}  class_weights={np.round(weights, 3).tolist()}")

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)

    def to_hf_dataset(sub_df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict({"text": sub_df["text"].tolist(), "labels": sub_df["label_id"].astype(int).tolist()})
        return ds.map(
            lambda batch: tok(batch["text"], truncation=True, max_length=args.max_len),
            batched=True,
            remove_columns=["text"],
        )

    train_ds = to_hf_dataset(train)
    val_ds = to_hf_dataset(val)

    def compute_metrics(eval_pred) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
            "accuracy": float(accuracy_score(labels, preds)),
        }

    class WeightedTrainer(Trainer):
        def __init__(self, *trainer_args, class_weights=None, **trainer_kwargs):
            super().__init__(*trainer_args, **trainer_kwargs)
            self._cw = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            weight = self._cw.to(outputs.logits.device) if self._cw is not None else None
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
            return (loss, outputs) if return_outputs else loss

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(active_labels),
        id2label=id2label,
        label2id=label2id,
    )

    ckpt_dir = args.out.parent / "checkpoints" / "marbert"
    targs = make_training_args(
        output_dir=str(ckpt_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=args.seed,
    )

    trainer = WeightedTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
        class_weights=weights,
    )
    trainer.train()

    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    (args.out / "training_meta.json").write_text(
        json.dumps({"base_model": args.base_model, "max_len": args.max_len, "labels": active_labels}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved model + tokenizer to {args.out.resolve()}")

    if len(test):
        logits = trainer.predict(to_hf_dataset(test)).predictions
        y_true = test["label"].tolist()
        y_pred = [active_labels[int(i)] for i in np.argmax(logits, axis=-1)]
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=active_labels, average="macro", zero_division=0)),
            "n": int(len(y_true)),
            "labels": active_labels,
        }
        report = classification_report(y_true, y_pred, labels=active_labels, zero_division=0)
        (args.out / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (args.out / "classification_report.txt").write_text(report, encoding="utf-8")
        print("\nTest metrics:", metrics)
        print(report)


if __name__ == "__main__":
    main()
