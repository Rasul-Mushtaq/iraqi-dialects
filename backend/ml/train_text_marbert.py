"""Fine-tune UBC-NLP/MARBERTv2 with class-weighted cross-entropy and early stopping on macro-F1.

    python -m ml.train_text_marbert [--epochs 5] [--batch-size 32] [--lr 2e-5]

Saves the best checkpoint to models/marbert/ and test reports to models/reports/text_marbert_*.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.preprocessing import DATA_DIR, LABELS, MODELS_DIR, normalize_text
from ml.evaluate import build_weighted_trainer, class_weights, make_hf_compute_metrics, make_training_args, save_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_DIR / "text.csv")
    ap.add_argument("--base-model", default="UBC-NLP/MARBERTv2")
    ap.add_argument("--out", type=Path, default=MODELS_DIR / "marbert")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, set_seed)

    set_seed(args.seed)
    if not args.data.exists():
        sys.exit(f"{args.data} not found. Run `python -m ml.data_loader` first.")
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
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    if val.empty:  # carve a validation set out of train if the loader produced none
        val = train.sample(frac=0.1, random_state=args.seed)
        train = train.drop(val.index)

    tok = AutoTokenizer.from_pretrained(args.base_model)

    def to_ds(d: pd.DataFrame):
        ds = Dataset.from_dict({"text": d["text"].tolist(), "labels": d["label_id"].astype(int).tolist()})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len), batched=True,
                      remove_columns=["text"])

    train_ds, val_ds = to_ds(train), to_ds(val)
    weights = class_weights(train["label_id"], num_classes=len(active_labels))
    print(f"labels={active_labels} train={len(train)} val={len(val)} test={len(test)}  class weights={np.round(weights, 3).tolist()}")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(active_labels),
        id2label=id2label, label2id=label2id)

    targs = make_training_args(
        output_dir=str(MODELS_DIR / "checkpoints" / "marbert"),
        eval_strategy="epoch", save_strategy="epoch",
        learning_rate=args.lr, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size * 2,
        weight_decay=0.01, warmup_ratio=0.1, logging_steps=50,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        save_total_limit=2, fp16=torch.cuda.is_available(), report_to="none", seed=args.seed,
    )
    Trainer = build_weighted_trainer()
    trainer = Trainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=make_hf_compute_metrics(active_labels),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)], class_weights=weights,
    )
    trainer.train()

    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    (args.out / "training_meta.json").write_text(json.dumps(
        {"base_model": args.base_model, "max_len": args.max_len, "labels": active_labels}, indent=2))
    print(f"Saved {args.out}")

    if len(test):
        logits = trainer.predict(to_ds(test)).predictions
        save_report(test["label"].tolist(), [active_labels[int(i)] for i in logits.argmax(-1)], "text_marbert", labels=active_labels)


if __name__ == "__main__":
    main()
