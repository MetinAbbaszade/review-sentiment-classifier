# Product Review Sentiment Classifier

Sentiment classifier for Amazon product reviews (**positive / neutral / negative**).
Compares a classical **TF-IDF + Logistic Regression** baseline with a **pretrained transformer**
on an identical train/test split, evaluated with per-class precision, recall and F1,
class-imbalance handling and error analysis.

---

## Dataset

| | |
|---|---|
| **Source** | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UCSD) |
| **Category** | `All_Beauty` |
| **Raw size** | 701,528 reviews |
| **Used sample** | 15,000 reviews (random, seed 42) |
| **Fields used** | `rating` (1–5 stars), `title`, `text` |

### Label mapping

The dataset has star ratings, not sentiment labels, so labels are derived from the stars:

| Stars | Label |
|---|---|
| 1–2 ★ | negative |
| 3 ★ | neutral |
| 4–5 ★ | positive |

### Preparation steps (`src/prepare_data.py`)

1. Read the raw JSON Lines file and keep only `rating`, `title` and `text`.
2. Strip leading/trailing whitespace from title and text.
3. Combine title and text into one `review` field (`"Title. Text"`), because titles often carry the strongest sentiment ("Total waste of money").
4. Drop rows with an invalid rating or no text → **0 rows** removed.
5. Drop exact duplicate reviews → **29,911 rows** removed (701,528 → 671,617). The same review can appear under several product variants; keeping duplicates could put a review in train and its copy in test (data leakage).
6. Map stars to labels.
7. Take a **random sample of 15,000** reviews with a fixed seed (42). The sample is **not balanced on purpose**, so the natural class distribution is kept.
8. Give every review a permanent `id` (`r00000` … `r14999`), used later by the split file.

Text is **not** cleaned further in this step (e.g. HTML tags such as `<br />` are still present). Cleaning is model-specific and is done in the preprocessing step.

Output: `data/processed/reviews.csv` with columns `id, rating, label, title, text, review`.

### Star distribution (sample)

| Stars | Count |
|---|---|
| 1 ★ | 2,206 |
| 2 ★ | 910 |
| 3 ★ | 1,233 |
| 4 ★ | 1,765 |
| 5 ★ | 8,886 |

The distribution is J-shaped, which is typical for Amazon: people mostly review when they love or hate a product.

## Preprocessing

## Train/test split

## Models

### Classical baseline

### Transformer

## Results

## Class imbalance

**Measured** on the 15,000-review sample:

| Label | Count | Share |
|---|---|---|
| positive | 10,651 | 71.0% |
| negative | 3,116 | 20.8% |
| neutral | 1,233 | 8.2% |

Consequences:

- A model that always predicts "positive" would already reach **71% accuracy**, so accuracy alone is misleading. Models are compared with **per-class precision/recall/F1 and macro F1**.
- **Neutral is the minority class** (8.2%) and is expected to be the hardest to predict.

## Error analysis

## Deployment verdict

## How to reproduce

Requirements: Python 3.12, macOS (Apple Silicon) or Linux.

```bash
# 1. Environment
/opt/homebrew/bin/python3.12 -m venv .venv   # or: python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt               # exact versions: requirements-lock.txt

# 2. Download the raw data (not included in the repo, ~hundreds of MB)
curl -L -o data/raw/All_Beauty.jsonl \
  https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl

# 3. Prepare the dataset
python src/prepare_data.py
```

## Project structure

```
review-sentiment/
├── data/
│   ├── raw/            # original Amazon file (git-ignored)
│   └── processed/      # reviews.csv (and later split.csv)
├── src/
│   └── prepare_data.py # Step 1: load, label, deduplicate, sample
├── results/            # metrics, charts, error analysis
├── requirements.txt
├── requirements-lock.txt
└── README.md
```