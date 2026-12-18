"""Build a balanced, leakage-free regional CSV from the cached Hugging Face dataset.

Usage (from backend/):
    python -m ml.build_regional_csv
    python -m ml.build_regional_csv --max-per-class 30000 --min-words 4
    python -m ml.build_regional_csv --high-only --max-per-class 25000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from app.services.preprocessing import DATA_DIR, LABELS

HF_DATASET_ID = "factlogic/iraqi-arabic-dialect-corpus-v2"
SUBDIALECT_MAP = {
    "baghdad": "Baghdadi",
    "basra": "Southern",
    "mosul": "Northern",
}


def assign_group_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Group-aware stratified 80/10/10 split using thread_id to prevent thread leakage."""
    df = df.copy().reset_index(drop=True)
    if "thread_id" in df.columns:
        raw_tid = df["thread_id"]
        valid_tid = raw_tid.notna() & (raw_tid.astype(str).str.strip() != "")
        groups = np.where(
            valid_tid,
            raw_tid.astype(str).str.strip(),
            [f"__row_{i}" for i in range(len(df))],
        )
    else:
        groups = np.array([f"__row_{i}" for i in range(len(df))])

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df, df["label"], groups=groups))
    test_idx = folds[0][1]
    val_idx = folds[1][1]

    splits = np.full(len(df), "train", dtype=object)
    splits[val_idx] = "val"
    splits[test_idx] = "test"
    df["split"] = splits

    # Verify zero group overlap across splits
    g_series = pd.Series(groups)
    tr_g = set(g_series[df["split"] == "train"])
    va_g = set(g_series[df["split"] == "val"])
    te_g = set(g_series[df["split"] == "test"])
    overlap = (tr_g & va_g) | (tr_g & te_g) | (va_g & te_g)
    if overlap:
        raise RuntimeError(f"Group leakage detected across splits ({len(overlap)} shared groups).")

    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-per-class", type=int, default=30000, help="Maximum sampled rows per class (default: 30000)")
    ap.add_argument("--high-only", action="store_true", help="Restrict strictly to subset == 'high'")
    ap.add_argument("--min-words", type=int, default=4, help="Minimum whitespace word count (default: 4)")
    ap.add_argument("--extra-csv", action="append", type=Path, default=[],
                    help="Verified extra CSV(s) with columns text,label (e.g., 4th region Anbari/Middle_Euphrates)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for sampling and splitting")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "regional_iraqi.csv", help="Output CSV path")
    args = ap.parse_args()

    from datasets import load_dataset

    print(f"Loading {HF_DATASET_ID} split='train' ...")
    try:
        ds_raw = load_dataset(HF_DATASET_ID, split="train")
    except ValueError as exc:
        if "multiple" in str(exc) and "default" in str(exc):
            ds_raw = load_dataset(HF_DATASET_ID, "default", split="train")
        else:
            raise

    wanted_cols = ["id", "text", "subset", "subdialect_hint", "toxic_flag", "thread_id", "source_dataset", "source"]
    keep_cols = [c for c in wanted_cols if c in ds_raw.column_names]
    df = ds_raw.select_columns(keep_cols).to_pandas()
    print(f"Loaded raw rows: {len(df)}")

    # --- Map subdialect_hint -> regional label (for raw mapped counts) ---
    df["label"] = df["subdialect_hint"].map(SUBDIALECT_MAP)
    raw_mapped = df["label"].value_counts().reindex(LABELS, fill_value=0)
    print("\nRaw mapped counts (before quality filters):")
    for cls, cnt in raw_mapped.items():
        print(f"  {cls}: {cnt}")

    # --- Filter 1: drop toxic_flag == True (safe null handling) ---
    before = len(df)
    if "toxic_flag" in df.columns:
        df = df[~df["toxic_flag"].fillna(False).astype(bool)]
    print(f"\nAfter dropping toxic_flag True: {len(df)} (removed {before - len(df)})")

    # --- Filter 2: subset quality tier ---
    if "subset" in df.columns:
        allowed_subsets = ("high",) if args.high_only else ("high", "medium")
        df = df[df["subset"].isin(allowed_subsets)]
        print(f"After subset filter ({'|'.join(allowed_subsets)}): {len(df)}")

    # --- Filter 3: drop null/empty text and enforce --min-words ---
    df = df[df["text"].notna() & (df["text"].astype(str).str.strip() != "")]
    if args.min_words > 0:
        word_counts = df["text"].astype(str).str.split().str.len()
        df = df[word_counts >= args.min_words]
    print(f"After empty text & min_words >= {args.min_words} filter: {len(df)}")

    # --- Filter 4: keep only mapped regional classes ---
    df = df[df["label"].notna()].copy()

    # --- Optional: merge human-verified extra CSV(s) (e.g. Anbari or Middle_Euphrates) ---
    extra_parts = []
    extra_labels_seen = []
    for extra_path in args.extra_csv:
        if not extra_path.exists():
            raise SystemExit(f"--extra-csv not found: {extra_path}")
        edf = pd.read_csv(extra_path)
        edf.columns = [c.strip() for c in edf.columns]
        if "text" not in edf.columns or "label" not in edf.columns:
            raise SystemExit(f"{extra_path}: must contain 'text' and 'label' columns (got {list(edf.columns)})")
        edf = edf[edf["text"].notna() & edf["label"].notna()].copy()
        edf["text"] = edf["text"].astype(str)
        edf["label"] = edf["label"].astype(str).str.strip()
        edf = edf[(edf["text"].str.strip() != "") & (edf["label"] != "")]
        if args.min_words > 0:
            edf = edf[edf["text"].str.split().str.len() >= args.min_words]
        if "source" not in edf.columns:
            edf["source"] = f"verified:{extra_path.name}"
        if "thread_id" not in edf.columns:
            edf["thread_id"] = np.nan
        extra_labels_seen.extend(edf["label"].unique().tolist())
        extra_parts.append(edf[["text", "label", "source", "thread_id"]])
        print(f"Loaded {len(edf)} verified rows from {extra_path} ({edf['label'].value_counts().to_dict()})")

    active_labels = list(LABELS) + [c for c in dict.fromkeys(extra_labels_seen) if c not in LABELS]

    if extra_parts:
        base_source = (
            df["source"].fillna("hf_dataset") if "source" in df.columns
            else df["source_dataset"].fillna("hf_dataset") if "source_dataset" in df.columns
            else "hf_dataset"
        )
        base_df = pd.DataFrame({
            "text": df["text"].astype(str),
            "label": df["label"].astype(str),
            "source": pd.Series(base_source, index=df.index).astype(str),
            "thread_id": df["thread_id"] if "thread_id" in df.columns else np.nan,
        })
        df = pd.concat([base_df] + extra_parts, ignore_index=True)

    filtered_counts = df["label"].value_counts().reindex(active_labels, fill_value=0)
    print("\nFiltered counts (after all quality filters):")
    for cls, cnt in filtered_counts.items():
        print(f"  {cls}: {cnt}")

    # --- Balance: sample up to --max-per-class per class, then shuffle ---
    balanced_parts = []
    for cls in active_labels:
        cls_df = df[df["label"] == cls]
        n = min(args.max_per_class, len(cls_df))
        if n == 0:
            raise SystemExit(f"No rows left for class '{cls}' after filtering.")
        balanced_parts.append(cls_df.sample(n=n, random_state=args.seed))

    balanced = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1.0, random_state=args.seed)
        .reset_index(drop=True)
    )

    final_counts = balanced["label"].value_counts().reindex(active_labels, fill_value=0)
    print(f"\nFinal balanced counts (max_per_class={args.max_per_class}):")
    for cls, cnt in final_counts.items():
        print(f"  {cls}: {cnt}")

    # --- Assemble output columns and group-aware stratified splits ---
    if "source" in balanced.columns:
        source_col = balanced["source"].fillna("hf_dataset")
    elif "source_dataset" in balanced.columns:
        source_col = balanced["source_dataset"].fillna("hf_dataset")
    else:
        source_col = "hf_dataset"

    out_data = {
        "text": balanced["text"].astype(str),
        "label": balanced["label"].astype(str),
        "source": source_col.astype(str),
    }
    if "thread_id" in balanced.columns:
        out_data["thread_id"] = balanced["thread_id"]

    out_df = pd.DataFrame(out_data)
    out_df = assign_group_splits(out_df, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"\nSaved balanced dataset to {args.out.resolve()} ({len(out_df)} rows)")
    print(f"Columns: {list(out_df.columns)}")
    if "thread_id" in out_df.columns:
        n_threads = out_df["thread_id"].dropna().nunique()
        print(f"Unique non-null thread_id groups: {n_threads} (0 cross-split thread leakage verified)")
    print("\nFinal train/val/test split distribution:")
    ct = pd.crosstab(out_df["label"], out_df["split"]).reindex(index=active_labels, columns=["train", "val", "test"], fill_value=0)
    print(ct.to_string())


if __name__ == "__main__":
    main()
