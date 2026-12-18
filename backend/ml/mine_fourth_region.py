"""Mine unlabeled (`subdialect_hint is None`) rows in `factlogic/iraqi-arabic-dialect-corpus-v2`
for candidate 4th-region pools (`Anbari` and `Middle_Euphrates`) for human review.

Does NOT merge candidates into training data automatically. Saves up to 200 random samples
per candidate region into:
  - backend/data/candidates_anbari_review.csv
  - backend/data/candidates_middle_euphrates_review.csv

Usage (from backend/):
    python -m ml.mine_fourth_region
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from app.services.preprocessing import DATA_DIR, normalize_text

HF_DATASET_ID = "factlogic/iraqi-arabic-dialect-corpus-v2"

# High-precision geographic mentions and strong regional cues (normalized Alef/tashkeel-stripped form).
# Word boundaries prevent substring false positives (e.g., هيت inside انتهيت, عانة inside إعانة).
ANBARI_CUES: List[Tuple[str, str]] = [
    ("الانبار", r"(?:ال)?انبار(?:ي|يين|ية|يه)?"),
    ("الرمادي", r"(?:ال)?رمادي"),
    ("الفلوجة", r"(?:ال)?فلوج[ةه]"),
    ("هيت", r"هيت"),
    ("حديثة", r"حديث[ةه]"),
    ("القائم", r"القائم"),
    ("راوة", r"راو[ةه]"),
    ("عانة", r"عان[ةه]"),
    ("الكرمة", r"(?:ال)?كرم[ةه]"),
    ("ابو غريب", r"ابو\s+غريب"),
    ("الرطبة", r"الرطب[ةه]"),
    ("الحبانية", r"(?:ال)?حباني[ةه]"),
    ("الخالدية", r"الخالدي[ةه]"),
    ("الدليم", r"(?:ال)?دليم(?:ي|ين)?"),
    ("هسع", r"هسع"),
    ("وش تبي", r"وش\s+تبي"),
]

MIDDLE_EUPHRATES_CUES: List[Tuple[str, str]] = [
    ("النجف", r"(?:ال)?نجف(?:ي|يين)?"),
    ("كربلاء", r"كربلا(?:ء)?"),
    ("بابل", r"بابل(?:ي|يين)?"),
    ("الحلة", r"(?:ال)?حل[ةه]"),
    ("الديوانية", r"(?:ال)?ديواني[ةه]"),
    ("السماوة", r"(?:ال)?سماو[ةه]"),
    ("المثنى", r"المثنى"),
    ("الكوفة", r"(?:ال)?كوف[ةه]"),
    ("المسيب", r"المسيب"),
    ("القادسية", r"(?:ال)?قادسي[ةه]"),
    ("الهندية", r"الهندي[ةه]"),
    ("الرميثة", r"(?:ال)?رميث[ةه]"),
    ("الشامية", r"الشامي[ةه]"),
    ("عفك", r"عفك"),
    ("المناذرة", r"المناذر[ةه]"),
]


def _compile_cues(cues: List[Tuple[str, str]]) -> List[Tuple[str, re.Pattern]]:
    compiled = []
    for label, body in cues:
        # Allow optional single-letter Iraqi/Arabic proclitic (و/ب/ل/ك/ف) before word boundary
        pat = re.compile(rf"(?<!\w)(?:[وبلكف])?{body}(?!\w)")
        compiled.append((label, pat))
    return compiled


ANBARI_PATTERNS = _compile_cues(ANBARI_CUES)
ME_PATTERNS = _compile_cues(MIDDLE_EUPHRATES_CUES)


def find_cues(norm_text: str, patterns: List[Tuple[str, re.Pattern]]) -> List[str]:
    return [name for name, pat in patterns if pat.search(norm_text)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-size", type=int, default=200, help="Max random review samples per class (default: 200)")
    ap.add_argument("--min-words", type=int, default=4, help="Minimum whitespace word count (default: 4)")
    ap.add_argument("--seed", type=int, default=42)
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

    keep_cols = [c for c in ("text", "subdialect_hint", "toxic_flag", "subset", "decision", "source_dataset") if c in ds_raw.column_names]
    df = ds_raw.select_columns(keep_cols).to_pandas()

    # Keep only subdialect_hint is None / null
    none_df = df[df["subdialect_hint"].isna()].copy()
    print(f"Total subdialect_hint=None rows: {len(none_df)}")

    # Drop toxic_flag == True
    if "toxic_flag" in none_df.columns:
        none_df = none_df[~none_df["toxic_flag"].fillna(False).astype(bool)]
    print(f"Non-toxic None rows: {len(none_df)}")

    # Inspect decision['lexicon_region_hints'] across non-toxic None rows
    region_hint_counts: Counter = Counter()
    rows_with_hints = 0
    if "decision" in none_df.columns:
        for dec in none_df["decision"]:
            if isinstance(dec, dict):
                hints = dec.get("lexicon_region_hints")
                if hints is not None and len(hints) > 0:
                    rows_with_hints += 1
                    for h in hints:
                        region_hint_counts[str(h)] += 1
    print(f"\nMetadata check (decision['lexicon_region_hints'] across non-toxic None rows):")
    print(f"  Rows with non-empty lexicon_region_hints: {rows_with_hints}")
    if region_hint_counts:
        for hint, cnt in region_hint_counts.most_common():
            print(f"    {hint}: {cnt}")
    else:
        print("    (No region hints populated in decision['lexicon_region_hints'].)")

    # Filter to non-empty text with >= min_words
    none_df = none_df[none_df["text"].notna() & (none_df["text"].astype(str).str.strip() != "")]
    word_counts = none_df["text"].astype(str).str.split().str.len()
    clean_df = none_df[word_counts >= args.min_words].copy()
    print(f"\nClean non-toxic None rows (min_words >= {args.min_words}): {len(clean_df)}")

    clean_df["norm"] = clean_df["text"].map(normalize_text)
    source_col = clean_df["source_dataset"].fillna("hf_dataset") if "source_dataset" in clean_df.columns else "hf_dataset"
    clean_df["source"] = source_col

    anbari_rows: List[dict] = []
    me_rows: List[dict] = []
    anbari_cue_counts: Counter = Counter()
    me_cue_counts: Counter = Counter()
    overlap_count = 0

    for row in clean_df.itertuples(index=False):
        a_cues = find_cues(row.norm, ANBARI_PATTERNS)
        m_cues = find_cues(row.norm, ME_PATTERNS)
        if a_cues and m_cues:
            overlap_count += 1
            continue  # skip multi-region mentions to keep candidate pools high-precision
        if a_cues:
            anbari_cue_counts.update(a_cues)
            anbari_rows.append({
                "text": row.text,
                "matched_cue": ", ".join(a_cues),
                "source": row.source,
                "verified_label": "",
            })
        elif m_cues:
            me_cue_counts.update(m_cues)
            me_rows.append({
                "text": row.text,
                "matched_cue": ", ".join(m_cues),
                "source": row.source,
                "verified_label": "",
            })

    print(f"\nCandidate pool counts (exclusive single-region cue matches, skipped {overlap_count} multi-region overlaps):")
    print(f"  Anbari:           {len(anbari_rows)}")
    print(f"  Middle_Euphrates: {len(me_rows)}")

    print("\nTop Anbari matched cues:")
    for cue, cnt in anbari_cue_counts.most_common(12):
        print(f"  {cue}: {cnt}")

    print("\nTop Middle_Euphrates matched cues:")
    for cue, cnt in me_cue_counts.most_common(12):
        print(f"  {cue}: {cnt}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows, out_name in [
        ("Anbari", anbari_rows, "candidates_anbari_review.csv"),
        ("Middle_Euphrates", me_rows, "candidates_middle_euphrates_review.csv"),
    ]:
        out_df = pd.DataFrame(rows, columns=["text", "matched_cue", "source", "verified_label"])
        if len(out_df) > args.sample_size:
            out_df = out_df.sample(n=args.sample_size, random_state=args.seed).reset_index(drop=True)
        out_path = DATA_DIR / out_name
        out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"Saved {len(out_df)} {name} review samples -> {out_path}")


if __name__ == "__main__":
    main()
