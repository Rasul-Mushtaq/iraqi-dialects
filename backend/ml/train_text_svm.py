"""Word(1,2) + char_wb(2,5) TF-IDF -> CalibratedClassifierCV(LinearSVC(class_weight='balanced')).

    python -m ml.train_text_svm [--data data/regional_iraqi.csv] [--C 0.5]

Saves:
  - models/text_svm.joblib (pipeline + averaged SVM coefficients for token highlighting)
  - models/text_svm_errors.csv (top 50 high-confidence test misclassifications)
  - models/reports/text_svm_* (metrics, classification report, confusion matrix, top n-grams)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.services.preprocessing import DATA_DIR, LABELS, MODELS_DIR, normalize_text
from ml.evaluate import REPORTS_DIR, save_report


def build_pipeline(C: float, cv: int):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b",
                                 min_df=3, sublinear_tf=True, max_features=300_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=3, sublinear_tf=True, max_features=500_000)),
    ])
    clf = CalibratedClassifierCV(
        LinearSVC(C=C, class_weight="balanced", max_iter=10_000),
        cv=cv,
        method="sigmoid",
    )
    return Pipeline([("features", features), ("clf", clf)])


def averaged_coef(pipe) -> np.ndarray:
    coefs = []
    for cc in pipe.named_steps["clf"].calibrated_classifiers_:
        est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator")
        c = est.coef_
        coefs.append(np.vstack([-c[0], c[0]]) if c.shape[0] == 1 else c)  # binary edge case
    return np.mean(coefs, axis=0).astype(np.float32)


def save_error_analysis(test_df: pd.DataFrame, y_pred: list[str], proba: np.ndarray, out_path: Path, top_k: int = 50) -> None:
    """Export top_k highest-confidence misclassified test rows for qualitative error analysis."""
    y_true = test_df["label"].tolist()
    conf = proba.max(axis=1)
    err_mask = [t != p for t, p in zip(y_true, y_pred)]
    err_df = pd.DataFrame({
        "text": test_df["text"].astype(str).tolist(),
        "true_label": y_true,
        "pred_label": y_pred,
        "confidence": np.round(conf, 4),
    })[err_mask]
    err_df = err_df.sort_values("confidence", ascending=False).head(top_k).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    err_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(err_df)} high-confidence errors to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_DIR / "text.csv")
    ap.add_argument("--extra-csv", action="append", type=Path, default=[],
                    help="Optional verified extra CSV(s) with text,label columns (split 80/20 if no split column)")
    ap.add_argument("--out", type=Path, default=MODELS_DIR / "text_svm.joblib")
    ap.add_argument("--C", type=float, default=0.5)
    args = ap.parse_args()

    if not args.data.exists():
        sys.exit(f"{args.data} not found. Run `python -m ml.build_regional_csv` or `python -m ml.data_loader` first.")
    df = pd.read_csv(args.data)
    if args.extra_csv:
        extra_frames = []
        for ep in args.extra_csv:
            if not ep.exists():
                sys.exit(f"--extra-csv not found: {ep}")
            edf = pd.read_csv(ep)
            if "text" not in edf.columns or "label" not in edf.columns:
                sys.exit(f"{ep} must contain 'text' and 'label' columns.")
            if "split" not in edf.columns and "split" in df.columns:
                from sklearn.model_selection import train_test_split

                tr_e, te_e = train_test_split(edf, test_size=0.1, random_state=42,
                                              stratify=edf["label"] if edf["label"].nunique() > 1 else None)
                tr_e = tr_e.copy()
                te_e = te_e.copy()
                tr_e["split"] = "train"
                te_e["split"] = "test"
                edf = pd.concat([tr_e, te_e], ignore_index=True)
            extra_frames.append(edf)
        df = pd.concat([df] + extra_frames, ignore_index=True)

    df = df[df["text"].notna() & df["label"].notna()].copy()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"] != ""].copy()
    df["norm"] = df["text"].map(normalize_text)
    df = df[df["norm"].str.len() > 0].reset_index(drop=True)
    if df.empty:
        sys.exit(f"No usable rows in {args.data}.")

    present = set(df["label"].unique())
    active_labels = [l for l in LABELS if l in present] + sorted(present - set(LABELS))

    if "split" in df.columns:
        train, test = df[df["split"] != "test"], df[df["split"] == "test"]
    else:
        from sklearn.model_selection import train_test_split

        train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

    min_count = int(train["label"].value_counts().min())
    if min_count < 2:
        sys.exit("Every class in train needs at least 2 examples for calibration.")
    pipe = build_pipeline(args.C, cv=min(3, min_count))
    print(f"Training on {len(train)} texts across {active_labels} ({train['label'].value_counts().to_dict()})")
    pipe.fit(train["norm"], train["label"])

    coef = averaged_coef(pipe)
    classes = list(pipe.classes_)
    names = pipe.named_steps["features"].get_feature_names_out()
    top = {c: [names[j].split("__", 1)[1] for j in np.argsort(coef[i])[::-1][:30]] for i, c in enumerate(classes)}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "text_svm_top_ngrams.json").write_text(json.dumps(top, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in classes:
        print(f"  top {c}: {' | '.join(top[c][:12])}")

    if len(test):
        test_proba = pipe.predict_proba(test["norm"])
        y_pred = [classes[int(i)] for i in test_proba.argmax(axis=1)]
        save_report(test["label"].tolist(), y_pred, "text_svm", labels=active_labels)
        save_error_analysis(test, y_pred, test_proba, args.out.parent / "text_svm_errors.csv", top_k=50)
    else:
        print("No test split; skipped evaluation.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "coef": coef, "classes": classes, "labels": active_labels}, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
