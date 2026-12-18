"""Audio dialect models on 16 kHz mono, 5-second chunks.

    python -m ml.train_audio_w2v2 --model mfcc [--clf rf|mlp]     # lightweight baseline -> models/audio_mfcc.joblib
    python -m ml.train_audio_w2v2 --model wav2vec2 [--epochs 10]   # XLSR-53 fine-tune     -> models/wav2vec2/

Evaluation is file-level: chunk probabilities are averaged per clip (as in the API).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.preprocessing import (CHUNK_SAMPLES, DATA_DIR, LABELS, MODELS_DIR, TARGET_SR,
                                        AudioDecodeError, load_audio_file, mfcc_features, prepare_chunks)
from ml.evaluate import build_weighted_trainer, class_weights, make_hf_compute_metrics, make_training_args, save_report

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("train_audio")


def load_index(csv: Path) -> pd.DataFrame:
    if not csv.exists():
        sys.exit(f"{csv} not found. Run `python -m ml.data_loader` first.")
    df = pd.read_csv(csv)
    df = df[df["audio_path"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    if df.empty:
        sys.exit("No audio files found on disk.")
    return df


def clip_chunks(path: str):
    try:
        return prepare_chunks(load_audio_file(path))
    except (AudioDecodeError, OSError) as exc:
        log.warning("skip %s: %s", path, exc)
        return []


# ------------------------------------------------------------------ MFCC baseline
def featurize(df: pd.DataFrame):
    X, y, fid = [], [], []
    for i, row in enumerate(df.itertuples()):
        for c in clip_chunks(row.audio_path):
            X.append(mfcc_features(c))
            y.append(row.label)
            fid.append(row.Index)
        if (i + 1) % 200 == 0:
            log.info("  featurized %d/%d clips", i + 1, len(df))
    return np.array(X), np.array(y), np.array(fid)


def oversample(X, y, seed):
    rng = np.random.default_rng(seed)
    labels, counts = np.unique(y, return_counts=True)
    idx = np.concatenate([rng.choice(np.where(y == l)[0], counts.max(), replace=True) for l in labels])
    return X[idx], y[idx]


def train_mfcc(df: pd.DataFrame, args) -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    train, test = df[df["split"] != "test"], df[df["split"] == "test"]
    Xtr, ytr, _ = featurize(train)
    if len(Xtr) == 0:
        sys.exit("No decodable training audio.")
    if args.clf == "rf":
        model = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=-1,
                                       random_state=args.seed)
    else:  # MLP has no class_weight, so balance by oversampling
        Xtr, ytr = oversample(Xtr, ytr, args.seed)
        model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                                                              max_iter=400, random_state=args.seed))
    log.info("Fitting %s on %d chunks", args.clf, len(Xtr))
    model.fit(Xtr, ytr)
    classes = list(model.classes_)

    if len(test):
        Xte, _, fte = featurize(test)
        proba = model.predict_proba(Xte)
        y_true, y_pred = [], []
        for f in np.unique(fte):
            y_true.append(df.loc[f, "label"])
            y_pred.append(classes[int(proba[fte == f].mean(axis=0).argmax())])
        save_report(y_true, y_pred, f"audio_mfcc_{args.clf}", labels=classes)

    out = MODELS_DIR / "audio_mfcc.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": classes, "labels": classes, "kind": args.clf,
                 "features": "mfcc40+delta+delta2 mean/std (240)"}, out)
    log.info("Saved %s", out)


# ------------------------------------------------------------------ wav2vec2-XLSR
def build_chunk_index(df: pd.DataFrame, cache: Path, label2id: dict) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, row in enumerate(df.itertuples()):
        key = hashlib.md5(str(row.audio_path).encode()).hexdigest()[:16]
        existing = sorted(cache.glob(f"{key}_*.npy"))
        if existing:
            paths = [str(p) for p in existing]
        else:
            paths = []
            for k, c in enumerate(clip_chunks(row.audio_path)):
                p = cache / f"{key}_{k}.npy"
                np.save(p, c.astype(np.float32))
                paths.append(str(p))
        rows += [{"chunk_path": p, "labels": label2id[str(row.label)], "file_id": int(row.Index), "split": row.split}
                 for p in paths]
        if (i + 1) % 200 == 0:
            log.info("  chunked %d/%d clips", i + 1, len(df))
    return pd.DataFrame(rows)


def train_w2v2(df: pd.DataFrame, args) -> None:
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForAudioClassification, EarlyStoppingCallback, Wav2Vec2FeatureExtractor,
                              set_seed)

    set_seed(args.seed)
    present = set(df["label"].astype(str).unique())
    active_labels = [l for l in LABELS if l in present] + sorted(present - set(LABELS))
    label2id = {l: i for i, l in enumerate(active_labels)}
    id2label = {i: l for i, l in enumerate(active_labels)}
    idx = build_chunk_index(df, DATA_DIR / "cache" / "w2v2_chunks", label2id)
    train, val, test = (idx[idx["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if val.empty:
        val = train.sample(frac=0.1, random_state=args.seed)
        train = train.drop(val.index).reset_index(drop=True)
        val = val.reset_index(drop=True)

    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=TARGET_SR, padding_value=0.0,
                                  do_normalize=True, return_attention_mask=True)

    def transform(batch):
        arrays = [np.load(p) for p in batch["chunk_path"]]
        feats = fe(arrays, sampling_rate=TARGET_SR, padding="max_length", max_length=CHUNK_SAMPLES,
                   truncation=True, return_attention_mask=True)
        return {"input_values": list(feats["input_values"]), "attention_mask": list(feats["attention_mask"]),
                "labels": batch["labels"]}

    def to_ds(d):
        ds = Dataset.from_pandas(d[["chunk_path", "labels"]], preserve_index=False)
        ds.set_transform(transform)
        return ds

    weights = class_weights(train["labels"], num_classes=len(active_labels))
    log.info("labels=%s chunks train=%d val=%d test=%d  class weights=%s", active_labels, len(train), len(val), len(test),
             np.round(weights, 3).tolist())

    model = AutoModelForAudioClassification.from_pretrained(
        args.base_model, num_labels=len(active_labels), id2label=id2label,
        label2id=label2id)
    model.freeze_feature_encoder()  # keep the CNN front-end frozen; fine-tune transformer + head

    targs = make_training_args(
        output_dir=str(MODELS_DIR / "checkpoints" / "wav2vec2"),
        eval_strategy="epoch", save_strategy="epoch",
        learning_rate=args.lr, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, warmup_ratio=0.1, logging_steps=25,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        save_total_limit=2, fp16=torch.cuda.is_available(), report_to="none",
        remove_unused_columns=False, dataloader_num_workers=2, seed=args.seed,
    )
    Trainer = build_weighted_trainer()
    trainer = Trainer(model=model, args=targs, train_dataset=to_ds(train), eval_dataset=to_ds(val),
                      compute_metrics=make_hf_compute_metrics(active_labels), class_weights=weights,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)])
    trainer.train()

    out = MODELS_DIR / "wav2vec2"
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    fe.save_pretrained(str(out))
    (out / "training_meta.json").write_text(json.dumps({"base_model": args.base_model, "labels": active_labels,
                                                        "chunk_seconds": CHUNK_SAMPLES / TARGET_SR}, indent=2))
    log.info("Saved %s", out)

    if len(test):
        logits = trainer.predict(to_ds(test)).predictions
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        y_true, y_pred = [], []
        for f in test["file_id"].unique():
            mask = (test["file_id"] == f).to_numpy()
            y_true.append(active_labels[int(test.loc[mask, "labels"].iloc[0])])
            y_pred.append(active_labels[int(probs[mask].mean(axis=0).argmax())])
        save_report(y_true, y_pred, "audio_wav2vec2", labels=active_labels)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["mfcc", "wav2vec2"], required=True)
    ap.add_argument("--data", type=Path, default=DATA_DIR / "audio.csv")
    ap.add_argument("--clf", choices=["rf", "mlp"], default="rf", help="MFCC baseline classifier")
    ap.add_argument("--base-model", default="facebook/wav2vec2-large-xlsr-53")
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_index(args.data)
    log.info("%d clips: %s", len(df), df["label"].value_counts().to_dict())
    (train_mfcc if args.model == "mfcc" else train_w2v2)(df, args)


if __name__ == "__main__":
    main()
