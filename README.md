# Intra-Iraqi Dialect Identification

Classifies Iraqi Arabic **text** (and optionally **speech**) across regional varieties with token-level explanations.

## Scope & Dialect Classes

| Class | Region | Status |
|---|---|---|
| `Baghdadi` | Central Iraq, Baghdad | Verified (`factlogic/iraqi-arabic-dialect-corpus-v2`, `baghdad`) |
| `Southern` | Basra, Nasiriyah, Amarah, Najaf | Verified (`factlogic/iraqi-arabic-dialect-corpus-v2`, `basra`) |
| `Northern` | Mosul (Moslawi / *qeltu* speech) | Verified (`factlogic/iraqi-arabic-dialect-corpus-v2`, `mosul`) |
| `Anbari` | Ramadi and western Iraq | Planned (awaiting labeled data; marked in UI) |

The stack consists of a **FastAPI** backend (`backend/`) and a **React + Vite + Tailwind** frontend (`frontend/`). When `backend/models/` is empty, the API falls back to a marker-lexicon heuristic (`"mode": "heuristic_demo"`). Once trained artifacts exist in `backend/models/`, the API loads them automatically.

## Dataset Pipeline & Dialect-Safe Preprocessing

Source corpus: `factlogic/iraqi-arabic-dialect-corpus-v2` (1,016,784 training rows).

1. **Filtering (`backend/ml/build_regional_csv.py`):**
   - Drops rows with `toxic_flag == True` (5,000 rows removed).
   - Keeps quality tiers `subset in ("high", "medium")` (or strictly `"high"` with `--high-only`).
   - Drops empty texts and short generic replies below `--min-words` (default `4` whitespace-delimited words).
   - Maps `subdialect_hint` (`baghdad` -> `Baghdadi`, `basra` -> `Southern`, `mosul` -> `Northern`), skipping `None`.
   - Balances up to `--max-per-class` rows per class (default `30,000`, shuffled with `random_state=42`).
2. **Leakage-Free Splitting:**
   - Performs an 80% / 10% / 10% (`train` / `val` / `test`) **group-aware stratified split** via `StratifiedGroupKFold` keyed on `thread_id` (79,659 unique non-null thread groups in the 90k build), guaranteeing zero YouTube comment thread overlap across splits.
3. **Dialect-Safe Arabic Normalization (`backend/app/services/preprocessing.py`):**
   - Normalizes Alef variants (`أ إ آ ٱ` -> `ا`), removes diacritics (*tashkeel*) and *tatweel*, strips URLs/@mentions, and collapses repeated letters to length 2 (e.g., `هسهههه` -> `هسهه`).
   - Preserves Iraqi letters `چ`, `گ`, `پ`, `ڤ` and Latin code-switching tokens, which carry regional signal.

## Benchmarks (3 Verified Classes)

| Model | Dataset | Accuracy | Balanced Acc | Macro-F1 | Per-Class F1 (`Baghdadi` / `Southern` / `Northern`) |
|---|---|---|---|---|---|
| TF-IDF + Calibrated LinearSVC (`C=0.5`) | 15k balanced (`5k`/class, `n=1500` test) | 0.7047 | 0.7047 | 0.7042 | 0.67 / 0.71 / 0.73 |
| TF-IDF (`min_df=3`) + Calibrated LinearSVC (`C=0.5`) | 90k balanced (`30k`/class, `min_words=4`, group split, `n=9243` test) | 0.7156 | 0.7157 | 0.7148 | 0.68 / 0.71 / 0.76 |
| `UBC-NLP/MARBERTv2` (class-weighted, fp16) | 90k balanced (`regional_iraqi.csv`) | Ready (Colab T4 GPU) | — | — | Train via `ml/train_marbert_colab.py` |

Note: Audio models (`MFCC` and `Wav2Vec2-XLSR-53`) are implemented in `backend/ml/train_audio_w2v2.py` and `backend/app/services/audio_inference.py`, pending labeled regional audio corpora.

## Local Setup & Run

Requirements: Python 3.10+, Node 18+, and `ffmpeg` on `PATH` (for browser WebM/OGG audio decoding).

### 1. Environment Setup

```bash
# Backend (existing virtual environment in backend/.venv)
cd backend
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Frontend
cd ../frontend
npm install
```

### 2. Build Dataset & Train Text Baseline (CPU)

Run from `backend/` with `.venv` active:

```bash
python -m ml.build_regional_csv --max-per-class 30000 --min-words 4
python -m ml.train_text_svm --data data/regional_iraqi.csv
```

Outputs:
- `backend/data/regional_iraqi.csv` (`text, label, source, thread_id, split`)
- `backend/models/text_svm.joblib`
- `backend/models/text_svm_errors.csv` (top 50 high-confidence test misclassifications)
- `backend/models/reports/text_svm_*` (metrics JSON, classification report, confusion matrix CSV/PNG, top n-grams JSON)

### Adding a Verified 4th Region (Zero Synthetic Data)

Synthetic or LLM-generated dialect text is deliberately excluded from training and evaluation to avoid fabricated lexical stereotypes and artificially inflated test scores. Instead, candidate pools for a 4th class (`Anbari` or `Middle_Euphrates`) can be mined from the unlabeled `subdialect_hint = None` rows in the corpus and manually verified:

```bash
# 1. Mine candidate pools for human review (writes 200-row review CSVs in backend/data/)
python -m ml.mine_fourth_region

# 2. After human review (CSV with columns `text,label`), plug into the balanced dataset & retrain:
python -m ml.build_regional_csv --max-per-class 30000 --min-words 4 --extra-csv data/verified_4th_region.csv
python -m ml.train_text_svm --data data/regional_iraqi.csv
```

Both scripts and `/api/health` discover labels dynamically from the trained artifacts without mixing unverified candidate rows into `regional_iraqi.csv`.

### 3. Start Backend & Frontend

```bash
# Terminal 1 (from backend/ with .venv active)
uvicorn app.main:app --reload --port 8000

# Terminal 2 (from frontend/)
npm run dev
```

- Frontend: `http://localhost:5173` (proxies `/api` to `:8000`)
- API docs: `http://localhost:8000/docs`

## Fine-Tuning MARBERTv2 on Google Colab (T4 GPU)

Because transformer fine-tuning is slow on CPU, use the self-contained script `backend/ml/train_marbert_colab.py` on a free Google Colab T4 GPU. Upload `backend/data/regional_iraqi.csv` and `backend/ml/train_marbert_colab.py` to `/content/`, then run:

```bash
!pip install -q transformers datasets accelerate scikit-learn torch pandas numpy
!python train_marbert_colab.py --data regional_iraqi.csv --out models/marbert --epochs 5 --batch-size 32
!zip -r marbert_weights.zip models/marbert && python -c "from google.colab import files; files.download('marbert_weights.zip')"
```

Extract `marbert_weights.zip` locally so `backend/models/marbert/config.json` and the tokenizer/weight files sit inside `backend/models/marbert/`. `TextInferenceService` detects and loads it automatically.

## API Reference

- `GET /api/health` — returns active `labels` (`["Baghdadi", "Southern", "Northern"]` by default, or 4 classes when trained with `--extra-csv`), loaded model availability, mode, and `ffmpeg` status.
- `POST /api/predict/text` — accepts `{ "text": "...", "model_type": "svm" | "marbert" }` (if `marbert` is not trained locally, the service falls back to `svm` and sets `note`). Sets `"is_uncertain": true` (`"uncertainty_reason": "low_confidence" | "close_regions"`) whenever top-1 probability `< 0.50` or top-1 minus top-2 margin `< 0.12`.
- `POST /api/predict/batch` — accepts `{ "texts": ["...", ...], "model_type": "svm" | "marbert" }` (up to 50 sentences per request) and returns per-item predictions, uncertainty flags, and batch summary counts.

Example request:

```json
{
  "text": "شلونك عيني؟ هسه دا اروح للشغل",
  "model_type": "svm"
}
```

Example response:

```json
{
  "predicted_dialect": "Baghdadi",
  "probabilities": {
    "Baghdadi": 0.7013,
    "Southern": 0.2904,
    "Northern": 0.0083
  },
  "is_uncertain": false,
  "uncertainty_reason": null,
  "token_attributions": [
    { "token": "هسه", "weight": 0.85 },
    { "token": "دا", "weight": 1.0 }
  ],
  "model_used": "svm",
  "mode": "trained",
  "inference_ms": 19,
  "note": null
}
```
