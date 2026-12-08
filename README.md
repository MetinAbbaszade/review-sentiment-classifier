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
| **Remove auto-generated star titles** ("Five Stars", "One Star", …) | ✅ | ✅ | **Label leakage**, see below |
| Fix the title artifact (`life?. Arrived` → `life? Arrived`) | ✅ | ✅ | Side effect of combining title and text |
| Collapse whitespace | ✅ | ✅ | Tidy |
| Lowercase | ✅ | ❌ | For TF-IDF, "Great" and "great" should be one feature. The transformer uses case. |
| Curly → straight apostrophe (`couldn’t` → `couldn't`) | ✅ | ❌ | One spelling per word for TF-IDF |
| Expand negations (`doesn't` → `does not`) | ✅ | ❌ | scikit-learn's tokenizer splits `doesn't` into `doesn` + `t` and drops the `t`, so the negation would be lost. Keeping `not` as a word lets bigrams like "not good" be learned. |

**Deliberately not done:**

- **Stop-word removal:** standard lists contain "not", "no" and "never", which would remove the most important negation signal.
- **Punctuation removal for the transformer:** "!" and "?" carry sentiment.
- **Stemming/lemmatisation:** little gain once bigrams are used, so the pipeline stays simpler.

**Label leakage: auto-generated star titles.** The first baseline's strongest features were "one star", "two stars", "three stars" and "five stars". Amazon automatically titled reviews without a customer-written title with their rating, so for these reviews **the label was written in the text**. The model was partly reading the rating instead of learning sentiment, which would not work on real-world text (support tickets or social posts never say "Four Stars").

- 1,372 reviews (9.1%) had such a title: Five Stars 840, Four Stars 187, One Star 145, Three Stars 118, Two Stars 80.
- Only exact auto-titles are removed. These reviews keep their text; the original `review` column is unchanged.
- No review became empty, so the set of reviews and the split are unchanged (same md5).
- 68 model inputs still contain an "N star(s)" phrase. These are written by customers themselves (e.g. "I'd give it five stars") and are kept as genuine sentiment.
- Effect on the baseline (validation): macro F1 0.691 → 0.673, neutral F1 0.391 → 0.331. The lower numbers are the honest ones.

**Results:**

| Check | Result |
|---|---|
| Auto-generated star titles removed | 1,372 (9.1%) |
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

Script: `src/train_baseline.py`. Model file: `models/baseline.joblib` (git-ignored, rebuilt by the script).

A scikit-learn `Pipeline`: **TF-IDF → Logistic Regression**, trained on `text_tfidf` of the train split.

| Component | Setting | Why |
|---|---|---|
| TF-IDF | `ngram_range=(1, 2)` | Words and word pairs, so phrases like "not good" become features |
| | `min_df=2` | Ignore terms seen in only one review (typos, noise) |
| | `max_df=0.95` | Ignore terms in almost every review |
| | `sublinear_tf=True` | Dampen repeated words (1 + log count) |
| Logistic Regression | `class_weight="balanced"` | Imbalance handling: errors on rare classes cost more |
| | `C` tuned on validation | Regularisation strength |

**Why Logistic Regression rather than Linear SVM:** both are allowed, but Logistic Regression outputs class probabilities, which are used for confidence in the error analysis and for a calibration check.

**Tuning C** (validation split, selected by macro F1, the test split is not used):

| C | macro F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|
| 0.1 | 0.661 | 0.742 | 0.351 | 0.892 |
| 0.3 | 0.669 | 0.753 | 0.350 | 0.903 |
| 1.0 | 0.661 | 0.746 | 0.322 | 0.915 |
| **3.0** | **0.673** | 0.766 | 0.331 | 0.923 |
| 10.0 | 0.664 | 0.766 | 0.299 | 0.926 |

The differences are small (≤ 0.012 macro F1) and partly noise, given only 185 neutral validation reviews. Larger C improves positive and negative but hurts neutral.

**Validation report (C = 3.0):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.755 | 0.777 | 0.766 | 467 |
| neutral | 0.308 | 0.357 | 0.331 | 185 |
| positive | 0.936 | 0.911 | 0.923 | 1,598 |
| **macro avg** | 0.666 | 0.682 | **0.673** | 2,250 |

Accuracy 83.7% (lazy baseline: 71.0%). Neutral is clearly the weakest class.

**Cost:**

| Metric | Value |
|---|---|
| Vocabulary (features) | 40,328 |
| Training time | 0.70 s |
| Prediction speed | 0.016 ms per review (CPU, batch) |
| Model size | 1.82 MB |

**Strongest features per class** (largest Logistic Regression weights):

| Class | Top features |
|---|---|
| negative | not, not good, cheap, horrible, disappointed, not recommend, not worth, no, money, does not |
| neutral | but, ok, however, not, soft great, okay, nice for, color did, eh do, weird |
| positive | great, love, perfect, best, amazing, my, easy, excellent, nice, beautiful |

- Negation features ("not good", "not recommend", "not worth", "does not") confirm that expanding contractions in preprocessing works.
- Neutral is driven by contrast words ("but", "however") and lukewarm words ("ok", "okay", "eh"), matching the mixed nature of 3★ reviews. It also has noisy features ("soft great", "color did") learned from few examples: neutral has no strong vocabulary of its own.

### Transformer

Script: `src/run_transformer.py`.

| | |
|---|---|
| **Model** | [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment) |
| **Fine-tuned?** | **No.** Used pretrained, as-is. It never sees our training data. |
| **What it was trained on** | Product reviews in six languages (English, Dutch, German, French, Spanish, Italian) |
| **Output** | 1–5 stars |
| **Input** | `text_transformer` (lightly cleaned natural text), truncated at 512 tokens |
| **Hardware** | Apple M4 GPU (MPS) |

**Why this model:** it was trained on product reviews, the same kind of text as our data. Models that output negative/neutral/positive directly exist (e.g. tweet-trained models), but the type of training text matters more than the output format, and converting stars to classes uses the same rule as our labels.

**Mapping stars to classes.** Class probabilities are P(negative) = P(1★) + P(2★), P(neutral) = P(3★), P(positive) = P(4★) + P(5★). Two rules were compared on the **validation** split, and the winner was applied unchanged to the test split:

| Mapping | How | macro F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|
| **argmax** ✅ | Most likely single star → its class | **0.749** | 0.843 | **0.457** | 0.948 |
| summed | Largest summed class probability | 0.742 | 0.834 | 0.442 | 0.951 |

`argmax` gives neutral a better chance: neutral has only one star (3★), while negative and positive each sum two stars under `summed`.

**Validation report (argmax mapping):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.795 | 0.897 | 0.843 | 467 |
| neutral | 0.422 | 0.497 | 0.457 | 185 |
| positive | 0.977 | 0.921 | 0.948 | 1,598 |
| **macro avg** | 0.731 | 0.772 | **0.749** | 2,250 |

Accuracy 88.1%. **Exact star match** (predicted 1–5 star = real star): **69.5%**, close to the 67% the model card reports for English, so the model behaves as expected on this data.

**Truncation:** 6 test reviews (0.3%) are longer than 512 tokens and are cut off. The median review is 34 tokens, so truncation has a negligible effect.

**Cost:**

| Metric | Value |
|---|---|
| Parameters | 167 M |
| Model size | ~638 MB (float32) |
| Load time | 2.7 s |
| Speed, batches of 32 | 19.2 ms per review (MPS) |
| Speed, one review at a time | 11.9 ms per review (MPS) |
| Training time | none (pretrained) |

Batching was *slower* per review than one-at-a-time here. Every review in a batch is padded to the longest review in that batch, so a single long review makes the GPU compute a lot of padding for all 32. The one-at-a-time timing also used only the first 100 validation reviews. Sorting reviews by length before batching would reduce the wasted padding.

Test predictions are saved to `results/transformer_predictions_test.csv` and evaluated together with the baseline in the Results section.

## Results

Script: `src/evaluate.py`. Both models are evaluated **once**, on the **same 2,250 test reviews**. The script checks that the transformer's saved predictions cover exactly the test ids from `split.csv` before computing any score. A "lazy" model that always predicts the majority class is included as a reference.

### Headline comparison (test set)

| Model | macro F1 | F1 negative | F1 neutral | F1 positive | Accuracy |
|---|---|---|---|---|---|
| Lazy (always positive) | 0.277 | 0.000 | 0.000 | 0.831 | 71.0% |
| TF-IDF + LogReg | 0.678 | 0.784 | 0.326 | 0.925 | 84.3% |
| **Transformer (nlptown)** | **0.763** | **0.871** | **0.463** | **0.956** | **89.6%** |

The lazy model reaches 71% accuracy while being useless (macro F1 0.277), which is why models are compared on per-class F1 and macro F1, not accuracy.

### Per-class metrics (test set)

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| TF-IDF + LogReg | negative | 0.762 | 0.807 | 0.784 | 467 |
| | neutral | 0.312 | 0.341 | 0.326 | 185 |
| | positive | 0.938 | 0.912 | 0.925 | 1,598 |
| Transformer | negative | 0.824 | 0.923 | 0.871 | 467 |
| | neutral | 0.455 | 0.470 | 0.463 | 185 |
| | positive | 0.975 | 0.937 | 0.956 | 1,598 |

### Cost

| Model | Speed, batch (ms/review) | Speed, one at a time (ms/review) | Model size | Training time | Device |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.016 | 0.19 | 1.8 MB | 0.7 s | CPU |
| Transformer | 19.2 | 11.9 | 638 MB | none (pretrained) | Apple M4 GPU |

The transformer is ~350× larger and ~60× (one at a time) to ~1,200× (batch) slower, even on a GPU.

### Confusion matrices (test set)

![Confusion matrices](results/confusion_matrices.png)

Rows = true class, columns = predicted class.

| TF-IDF + LogReg | pred negative | pred neutral | pred positive |
|---|---|---|---|
| **true negative** | 377 | 54 | 36 |
| **true neutral** | 62 | 63 | 60 |
| **true positive** | 56 | 85 | 1,457 |

| Transformer | pred negative | pred neutral | pred positive |
|---|---|---|---|
| **true negative** | 431 | 30 | 6 |
| **true neutral** | 66 | 87 | 32 |
| **true positive** | 26 | 74 | 1,498 |

### Agreement between the models

| | Reviews |
|---|---|
| Both right | 1,813 |
| Only transformer right | 203 |
| Only baseline right | 84 |
| Both wrong | 150 |

### Findings

- **Test results confirm validation.** Baseline macro F1 0.673 (validation) → 0.678 (test); transformer 0.749 → 0.763. Settings chosen on validation did not overfit it.
- **The transformer is better in every class**, +0.085 macro F1 overall. The biggest gain is on **neutral (+0.137)**, the class that needs context ("good, *but*…"). That is about 24 more neutral reviews found out of 185, a gap well above the noise of the small neutral set.
- **The transformer almost never confuses the two opposite poles.** True negative → predicted positive drops from 36 (baseline) to 6. True positive → predicted negative drops from 56 to 26. Negation and context, which a bag of words cannot see, are the likely reason.
- **Neutral is still the weakest class for both models.** The baseline spreads true neutrals almost evenly over all three classes (62 / 63 / 60). The transformer's most common error is **true neutral → predicted negative (66 of 185, 36%)**, matching the observation in the exploratory analysis that many 3★ reviews read like complaints.
- **Even the best model is wrong on more than half of its neutral predictions** (precision 0.455), partly because star ratings and text often disagree for 3★ reviews.
- **150 reviews fool both models.** These are candidates for label noise or genuinely ambiguous text, and are examined in the error analysis.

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

**Mitigation:** the baseline uses `class_weight="balanced"` (weight = total ÷ (3 × class count): positive ≈ 0.47, negative ≈ 1.60, neutral ≈ 4.06), so a missed neutral costs about 8.6× more than a missed positive during training.

**Does it help?** Script: `src/imbalance_check.py`. The same baseline (same data, same TF-IDF settings, same C = 3.0) is trained twice, with and without class weighting. Only that one setting differs. Output: `results/imbalance_comparison.csv`.

| Test set | No weighting | `balanced` | Change |
|---|---|---|---|
| **Neutral recall** | 0.130 | **0.341** | **+0.211** |
| Neutral precision | 0.444 | 0.312 | −0.132 |
| **Neutral F1** | 0.201 | **0.326** | **+0.125** |
| Negative recall | 0.762 | 0.807 | +0.045 |
| Positive recall | 0.972 | 0.912 | −0.060 |
| **Macro F1** | 0.636 | **0.678** | **+0.042** |
| Accuracy | **85.9%** | 84.3% | −1.6 |
| Times "neutral" was predicted (true: 185) | 54 | 202 | +148 |

The validation split shows the same pattern (neutral recall 0.124 → 0.357, macro F1 0.634 → 0.673).

- **Without weighting, the model mostly ignores neutral.** It predicts neutral only 54 times for 185 true neutral reviews, finding 13% of them. Guessing "positive" is usually safe, so the model learns to do that.
- **With weighting, it predicts neutral about as often as neutral really occurs** (202 vs. 185), and finds 2.6× more neutral reviews.
- **The trade-off:** more neutral guesses also means more false alarms (neutral precision −0.13) and some positives being called neutral (positive recall −0.06).
- **Accuracy goes down while macro F1 goes up.** Accuracy rewards the majority class, so judged by accuracy alone the unweighted model would look better, while being far worse for the minority class.

**Transformer:** it is used pretrained, without training, so class weighting does not apply. The reasoned decision for it is the star mapping: `argmax` was chosen on validation partly because it gives neutral (one star) a fairer chance than `summed` (where negative and positive each add up two stars).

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

# 7. Train the TF-IDF baseline
python src/train_baseline.py

# 8. Run the pretrained transformer (downloads the model once, ~670 MB)
python src/run_transformer.py

# 9. Evaluate both models on the test set
python src/evaluate.py

# 10. Check the effect of class weighting
python src/imbalance_check.py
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
│   ├── data_utils.py   # load_split(): the only way models load data
│   ├── train_baseline.py # Step 5: TF-IDF + Logistic Regression
│   ├── run_transformer.py # Step 6: pretrained transformer predictions
│   ├── evaluate.py     # Step 7: both models on the same test set
│   └── imbalance_check.py # Step 8: baseline with vs. without class weighting
├── models/             # trained models (git-ignored)
├── results/            # charts, tables, metrics, error analysis
│   ├── class_distribution.csv
│   ├── class_distribution.png
│   ├── length_by_class.csv
│   ├── split_summary.csv
│   ├── baseline_tuning.csv
│   ├── baseline_top_features.csv
│   ├── baseline_info.json
│   ├── transformer_mapping.csv
│   ├── transformer_predictions_validation.csv
│   ├── transformer_predictions_test.csv
│   ├── transformer_info.json
│   ├── metrics_per_class.csv
│   ├── comparison.csv
│   ├── confusion_matrices.png
│   ├── test_predictions_both.csv
│   └── imbalance_comparison.csv
├── requirements.txt
├── requirements-lock.txt
└── README.md
```