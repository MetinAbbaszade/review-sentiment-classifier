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

## Exploratory analysis

Script: `src/explore_data.py`. Outputs are saved in `results/`.

![Class distribution](results/class_distribution.png)

### Review length (words) per class

| Label | Mean | Median | Min | Max |
|---|---|---|---|---|
| negative | 35.1 | 25 | 2 | 556 |
| neutral | 44.1 | 29 | 3 | 721 |
| positive | 37.2 | 23 | 1 | 1,247 |

- **Neutral reviews are the longest.** 3★ reviewers tend to explain both sides ("good X, but bad Y"), and that mixed content is what makes neutral hard to classify.
- **Negative reviews are not longer than positive ones** (median 25 vs. 23 words). The common assumption that unhappy customers write more does not hold in this sample.
- The mean is clearly above the median in every class: a few very long reviews pull the average up, while a typical review is short (~25 words).
- The transformer reads at most 512 tokens (~350–400 words), so the few very long reviews will be truncated. With a median of ~25 words, this affects only a small number of reviews.

### Text quality

| Check | Count | Share |
|---|---|---|
| Reviews containing HTML (`<br />`) | 1,046 | 7.0% |
| Very short reviews (≤ 3 words) | 215 | 1.4% |

- HTML appears in 7% of reviews, so it is removed during preprocessing (otherwise "br" becomes a meaningless TF-IDF feature).
- Very short reviews are mostly positive (184 positive, 25 negative, 6 neutral), e.g. "Owner. Very good". They give a model very little to work with.

### Observations from example reviews

- **Neutral reviews often read like complaints.** Examples: "I ended up with a chemical burn…" (3★), "Decorations popped off… on the first wear" (3★). The star rating and the text disagree, so many neutral → negative errors are expected.
- **Slang:** "once you get it right it's bomb", where "bomb" means great.
- **Mixed sentiment:** a 1★ review that also contains praise ("Great idea…").
- **Negation without strong sentiment words:** "Does not smell like the old Jean Nate."
- **Small formatting artifact:** titles ending in "?" or "!" get an extra ". " when combined with the text (e.g. "past shelf life?. Arrived…"). It is tidied during preprocessing.

These observations are hypotheses to check in the error analysis.

## Preprocessing

Script: `src/preprocess.py`. Output: `data/processed/reviews_clean.csv` with columns
`id, rating, label, review, text_tfidf, text_transformer`.

The two models read text in different ways, so each gets its own cleaned version. The original `review` is kept unchanged for error analysis.

| Step | TF-IDF | Transformer | Why |
|---|---|---|---|
| Decode HTML entities (`&amp;` → `&`) | ✅ | ✅ | Web text encodes symbols |
| Remove HTML tags (`<br />`) | ✅ | ✅ | Present in 7% of reviews, carries no sentiment. Replaced with a space so words don't merge. |
| Remove URLs | ✅ | ✅ | No sentiment |
| Fix the title artifact (`life?. Arrived` → `life? Arrived`) | ✅ | ✅ | Side effect of combining title and text |
| Collapse whitespace | ✅ | ✅ | Tidy |
| Lowercase | ✅ | ❌ | For TF-IDF, "Great" and "great" should be one feature. The transformer uses case. |
| Curly → straight apostrophe (`couldn’t` → `couldn't`) | ✅ | ❌ | One spelling per word for TF-IDF |
| Expand negations (`doesn't` → `does not`) | ✅ | ❌ | scikit-learn's tokenizer splits `doesn't` into `doesn` + `t` and drops the `t`, so the negation would be lost. Keeping `not` as a word lets bigrams like "not good" be learned. |

**Deliberately not done:**

- **Stop-word removal:** standard lists contain "not", "no" and "never", which would remove the most important negation signal.
- **Punctuation removal for the transformer:** "!" and "?" carry sentiment.
- **Stemming/lemmatisation:** little gain once bigrams are used, so the pipeline stays simpler.

**Results:**

| Check | Result |
|---|---|
| Reviews with HTML | 1,046 → 0 |
| Reviews with an "n't" negation expanded for TF-IDF | 3,340 (22%) |
| Reviews empty after cleaning | 0 (all 15,000 kept) |

**Observations:**

- **Typos** are common (e.g. "wierd", "appllied"). For TF-IDF each misspelling is a separate, rare word. The transformer splits unknown words into sub-word pieces, so it is expected to cope better.
- **Some reviews are not in English** (e.g. a Spanish review: "Muy buen producto…"). They are kept, since they are part of real data. The transformer is multilingual, while the TF-IDF vocabulary is learned mostly from English, so this is a possible source of baseline errors.

## Train/test split

Script: `src/make_split.py`. Output: `data/processed/split.csv` (`id, split`), committed to the repo.

The split is created **once** and saved. Neither model splits the data itself: both load their data only through `load_split()` in `src/data_utils.py`, which joins `reviews_clean.csv` with `split.csv` on `id`. This guarantees that the baseline and the transformer are evaluated on exactly the same test reviews.

| Split | Share | Used for |
|---|---|---|
| train | 70% | Training the baseline |
| validation | 15% | Choosing baseline settings (the test set stays untouched) |
| test | 15% | Final evaluation of **both** models, used once |

- **Stratified** by label, so every split keeps the same class shares.
- **Fixed seed (42):** re-running the script produces an identical file.
- **Checks:** every review is in exactly one split, and none is missing.
- **Fingerprint:** `split.csv` md5 = `1161105daee7d91717b83462e0fd4b0c`

| Split | negative | neutral | positive | total | negative % | neutral % | positive % |
|---|---|---|---|---|---|---|---|
| train | 2,182 | 863 | 7,455 | 10,500 | 20.8 | 8.2 | 71.0 |
| validation | 467 | 185 | 1,598 | 2,250 | 20.8 | 8.2 | 71.0 |
| test | 467 | 185 | 1,598 | 2,250 | 20.8 | 8.2 | 71.0 |

The test set has only 185 neutral reviews, so each one is worth about 0.5 percentage points of neutral recall. Small differences in neutral scores between models should be read with that in mind.

The transformer is used pretrained (no training), so it is only run on the test split.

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

# 4. Explore the data (charts and tables go to results/)
python src/explore_data.py

# 5. Clean the text (one version per model)
python src/preprocess.py

# 6. Create the fixed train/validation/test split
python src/make_split.py
```

## Project structure

```
review-sentiment/
├── data/
│   ├── raw/            # original Amazon file (git-ignored)
│   └── processed/      # reviews.csv, reviews_clean.csv, split.csv
├── src/
│   ├── prepare_data.py # Step 1: load, label, deduplicate, sample
│   ├── explore_data.py # Step 2: class distribution, lengths, text quality
│   ├── preprocess.py   # Step 3: model-specific text cleaning
│   ├── make_split.py   # Step 4: fixed, stratified train/validation/test split
│   └── data_utils.py   # load_split(): the only way models load data
├── results/            # charts, tables, metrics, error analysis
│   ├── class_distribution.csv
│   ├── class_distribution.png
│   ├── length_by_class.csv
│   └── split_summary.csv
├── requirements.txt
├── requirements-lock.txt
└── README.md
```