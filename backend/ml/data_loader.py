"""Download, unify and split Iraqi dialect corpora.

Output (backend/data/):
    text.csv   columns: text, label, source, split
    audio.csv  columns: audio_path, label, source, text, split   (wavs saved as 16 kHz mono in data/audio/)

Labels are mapped onto Baghdadi / Southern / Northern (e.g. Central_Iraq -> Baghdadi,
Southern_Iraq -> Southern, Northern_Iraq -> Northern). Rows whose label cannot be mapped to one of the three
regions (country-level labels like "Iraqi", other countries) are dropped. Column names are auto-detected,
so check the printed summary after a run.

Usage (from backend/):
    python -m ml.data_loader
    python -m ml.data_loader --local-csv ../extra/anbari.csv --local-csv ../extra/mosul_audio.jsonl
    python -m ml.data_loader --skip-hf --local-csv my_labeled.csv

Local files: CSV or JSONL with a `label` column and either `text` or `audio_path`
(relative audio paths are resolved against the file's folder). Optional `source` column.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from app.services.preprocessing import DATA_DIR, LABELS, TARGET_SR, normalize_text, resample_to_16k

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("data_loader")

HF_SOURCES = [
    "hussainhadi/Iraqi-Arabic-NLP-Toolkit-IANLP",
    "ebubekr53/organic-iraqi-arabic-dialect-dataset",
    "Falah/classification_arabic_dialects",
]
TEXT_COLS = ["text", "sentence", "sentences", "content", "tweet", "utterance", "transcript",
             "transcription", "normalized_text", "raw_text"]
LABEL_COLS = ["label", "dialect", "region", "labels", "class", "dialect_label", "city", "province", "area"]

_ALIASES: List[Tuple[str, List[str]]] = [
    ("Northern", ["north", "mosul", "moslawi", "maslawi", "mosl", "qeltu", "nineveh", "ninawa", "موصل", "شمال"]),
    ("Southern", ["south", "basra", "basrah", "nasiriy", "nasiriyah", "amara", "maysan", "najaf", "dhi_qar",
                  "jnub", "جنوب", "بصر"]),
    ("Anbari", ["anbar", "ramadi", "fallujah", "falluja", "heet", "west", "غرب", "انبار", "رمادي"]),
    ("Baghdadi", ["baghdad", "central", "center", "بغداد", "وسط"]),
]


def normalize_label(raw) -> Optional[str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = re.sub(r"[\s\-]+", "_", str(raw).strip().lower())
    for canon in LABELS:
        if s == canon.lower():
            return canon
    for canon, keys in _ALIASES:
        if any(k in s for k in keys):
            return canon
    return None


def _pick(cols, candidates) -> Optional[str]:
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:60]


# ------------------------------------------------------------------ Hugging Face
def _extract(ds, source: str, audio_dir: Path, max_text: int, max_audio: int, seed: int):
    from datasets import Audio, ClassLabel

    feats = ds.features
    cols = list(feats)
    label_col = _pick(cols, LABEL_COLS)
    if not label_col:
        log.warning("  %s: no label column among %s, skipped", source, cols)
        return [], []
    text_col = _pick(cols, TEXT_COLS)
    audio_col = next((c for c, f in feats.items() if isinstance(f, Audio)), None)
    lab_feat = feats[label_col]

    def to_label(v):
        if isinstance(lab_feat, ClassLabel) and isinstance(v, (int, np.integer)):
            v = lab_feat.int2str(int(v))
        return normalize_label(v)

    if audio_col:
        audio_dir.mkdir(parents=True, exist_ok=True)
        import soundfile as sf

        audio_rows, text_rows = [], []
        for i, ex in enumerate(ds):
            canon = to_label(ex[label_col])
            if not canon:
                continue
            a = ex[audio_col]
            y = resample_to_16k(np.asarray(a["array"], dtype=np.float32), a["sampling_rate"])
            path = audio_dir / f"{_slug(source)}_{i}.wav"
            sf.write(path, y, TARGET_SR)
            txt = ex.get(text_col) if text_col else ""
            audio_rows.append({"audio_path": str(path.resolve()), "label": canon, "source": source,
                               "text": txt or ""})
            if txt:
                text_rows.append({"text": txt, "label": canon, "source": source})
            if max_audio and len(audio_rows) >= max_audio:
                break
        log.info("  %s: %d audio rows", source, len(audio_rows))
        return text_rows, audio_rows

    if not text_col:
        log.warning("  %s: no text or audio column among %s, skipped", source, cols)
        return [], []
    df = ds.select_columns([text_col, label_col]).to_pandas()
    df["label"] = df[label_col].map(to_label)
    df = df.dropna(subset=["label"]).rename(columns={text_col: "text"})[["text", "label"]]
    if max_text and len(df) > max_text:
        df = df.sample(max_text, random_state=seed)
    df["source"] = source
    log.info("  %s: %d text rows kept", source, len(df))
    return df.to_dict("records"), []


def load_hf(name: str, audio_dir: Path, max_text: int, max_audio: int, seed: int):
    try:
        from datasets import get_dataset_config_names, load_dataset
    except ImportError:
        log.error("`datasets` is not installed; skipping %s", name)
        return [], []
    try:
        configs = get_dataset_config_names(name) or [None]
    except Exception:  # noqa: BLE001
        configs = [None]
    text_rows, audio_rows = [], []
    for cfg in configs:
        try:
            dsd = load_dataset(name, cfg)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not load %s (%s): %s", name, cfg, exc)
            continue
        for split_name, ds in dsd.items():
            t, a = _extract(ds, f"{name}:{cfg or 'default'}:{split_name}", audio_dir, max_text, max_audio, seed)
            text_rows += t
            audio_rows += a
    return text_rows, audio_rows


# ------------------------------------------------------------------ local files
def load_local(path: Path):
    if path.suffix.lower() in (".jsonl", ".json"):
        try:
            df = pd.read_json(path, lines=True)
        except ValueError:
            df = pd.read_json(path)
    else:
        df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "label" not in df.columns:
        raise SystemExit(f"{path}: needs a 'label' column (got {list(df.columns)})")
    df["label"] = df["label"].map(normalize_label)
    dropped = df["label"].isna().sum()
    df = df.dropna(subset=["label"])
    if "source" not in df.columns:
        df["source"] = f"local:{path.name}"
    text_rows, audio_rows = [], []
    if "text" in df.columns:
        sub = df.dropna(subset=["text"])
        text_rows = sub[["text", "label", "source"]].to_dict("records")
    if "audio_path" in df.columns:
        for r in df.dropna(subset=["audio_path"]).itertuples():
            p = Path(r.audio_path)
            p = p if p.is_absolute() else (path.parent / p)
            if p.exists():
                audio_rows.append({"audio_path": str(p.resolve()), "label": r.label, "source": r.source,
                                   "text": getattr(r, "text", "") if isinstance(getattr(r, "text", ""), str) else ""})
            else:
                log.warning("  missing audio file: %s", p)
    log.info("  %s: %d text, %d audio rows (%d unmappable labels dropped)", path, len(text_rows),
             len(audio_rows), dropped)
    return text_rows, audio_rows


# ------------------------------------------------------------------ cleaning + splits
def assign_splits(df: pd.DataFrame, seed: int, val: float = 0.1, test: float = 0.1) -> pd.DataFrame:
    """Per-class (stratified) split. Classes with fewer than 3 rows stay in train."""
    df = df.copy()
    df["split"] = "train"
    for _, g in df.groupby("label"):
        idx = g.sample(frac=1.0, random_state=seed).index
        n = len(idx)
        if n < 3:
            continue
        n_test = max(1, int(round(n * test)))
        n_val = max(1, int(round(n * val)))
        df.loc[idx[:n_test], "split"] = "test"
        df.loc[idx[n_test:n_test + n_val], "split"] = "val"
    return df


def finalize_text(rows: List[dict], seed: int) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["text", "label", "source"])
    if df.empty:
        return df
    df["text"] = df["text"].astype(str)
    df["_norm"] = df["text"].map(normalize_text)
    df = df[df["_norm"].str.len() >= 3]
    conflicting = df.groupby("_norm")["label"].nunique()
    df = df[df["_norm"].map(conflicting) == 1].drop_duplicates("_norm")
    return assign_splits(df.drop(columns="_norm").reset_index(drop=True), seed)


def finalize_audio(rows: List[dict], seed: int) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["audio_path", "label", "source", "text"])
    if df.empty:
        return df
    df = df.drop_duplicates("audio_path").reset_index(drop=True)
    return assign_splits(df, seed)  # split by file, so chunks of one clip never leak across splits


def summarize(df: pd.DataFrame, name: str) -> None:
    if df.empty:
        print(f"\n{name}: no rows")
        return
    print(f"\n{name}: {len(df)} rows")
    print(pd.crosstab(df["label"], df["split"]).reindex(LABELS).fillna(0).astype(int).to_string())
    small = [l for l in LABELS if (df["label"] == l).sum() < 50]
    if small:
        print(f"  warning: few samples for {small}; add labeled data with --local-csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-csv", action="append", type=Path, default=[],
                    help="Labeled CSV/JSONL to merge (repeatable)")
    ap.add_argument("--skip-hf", action="store_true", help="Do not download Hugging Face datasets")
    ap.add_argument("--sources", nargs="*", default=HF_SOURCES, help="Hugging Face dataset ids")
    ap.add_argument("--max-text-per-source", type=int, default=0, help="0 = no limit")
    ap.add_argument("--max-audio-per-source", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = args.out_dir / "audio"
    text_rows, audio_rows = [], []

    if not args.skip_hf:
        for name in args.sources:
            log.info("Loading %s", name)
            t, a = load_hf(name, audio_dir, args.max_text_per_source, args.max_audio_per_source, args.seed)
            text_rows += t
            audio_rows += a
    for path in args.local_csv:
        log.info("Loading local %s", path)
        t, a = load_local(path)
        text_rows += t
        audio_rows += a

    text_df = finalize_text(text_rows, args.seed)
    audio_df = finalize_audio(audio_rows, args.seed)
    if text_df.empty and audio_df.empty:
        sys.exit("No usable rows. Check dataset ids / network, or pass --local-csv with labeled data.")
    if not text_df.empty:
        text_df.to_csv(args.out_dir / "text.csv", index=False)
    if not audio_df.empty:
        audio_df.to_csv(args.out_dir / "audio.csv", index=False)
    summarize(text_df, "text.csv")
    summarize(audio_df, "audio.csv")
    print(f"\nWritten to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
