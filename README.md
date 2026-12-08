# Product Review Sentiment Classifier

Sentiment classifier for Amazon product reviews (**positive / neutral / negative**).
Compares a classical **TF-IDF + Logistic Regression** baseline with a **pretrained transformer**
on an identical train/test split, evaluated with per-class precision, recall and F1,
class-imbalance handling and error analysis.

## Summary

| Model | Macro F1 (test) | F1 neg / neu / pos | Speed (one review) | Size |
|---|---|---|---|---|
| Lazy (always positive) | 0.277 | 0.000 / 0.000 / 0.831 | – | – |
| TF-IDF + Logistic Regression | 0.678 | 0.784 / 0.326 / 0.925 | **0.19 ms** (CPU) | **1.8 MB** |
| Transformer `nlptown/bert-base-multilingual-uncased-sentiment` (pretrained, **not fine-tuned**) | **0.763** | **0.871 / 0.463 / 0.956** | 11.9 ms (Apple M4 GPU) | 638 MB |

- **Data:** 15,000 Amazon Beauty reviews (Amazon Reviews 2023), 1–2★ / 3★ / 4–5★ → negative / neutral / positive. Imbalanced: 71% positive, 21% negative, 8% neutral.
- **Fair comparison:** both models are evaluated on the same saved, stratified test split (`data/processed/split.csv`, md5 `1161105daee7d91717b83462e0fd4b0c`).
- **Label leakage found and removed:** 9.1% of reviews had Amazon's auto-generated titles ("Five Stars"), which revealed the label.
- **Imbalance handling:** class weighting raises the baseline's neutral recall from 0.13 to 0.34 (macro F1 0.636 → 0.678), while accuracy drops, showing why accuracy alone misleads.
- **Systematic weakness:** mixed and lukewarm (mostly neutral) reviews. Contrast words ("but", "however") double the error rate of both models, and part of the neutral error is label noise (3★ ratings that contradict the text).
- **Verdict:** the transformer for real-time support triage (it misses ~36 vs. ~90 of 467 unhappy customers, at a speed that is still fast enough). The baseline when volume is huge, there is no GPU, or explainability is required.

## Contents

[Dataset](#dataset) · [Exploratory analysis](#exploratory-analysis) · [Preprocessing](#preprocessing) · [Train/test split](#traintest-split) · [Models](#models) · [Results](#results) · [Class imbalance](#class-imbalance) · [Error analysis](#error-analysis) · [Deployment verdict](#deployment-verdict) · [How to reproduce](#how-to-reproduce) · [Project structure](#project-structure)

### Requirements checklist

| Must-have | Where |
|---|---|
| Real dataset, ≥ 1,000 labelled examples | [Dataset](#dataset): 15,000 Amazon reviews |
| Classical baseline (TF-IDF + classifier) | [Classical baseline](#classical-baseline) |
| Transformer on the identical split (pretrained, stated explicitly) | [Transformer](#transformer) |
| Per-class precision / recall / F1 for both models | [Results](#results) |
| Imbalance measured + mitigation applied | [Class imbalance](#class-imbalance) |
| ≥ 5 misclassified examples with hypotheses | [Error analysis](#error-analysis): 8 examples |
| Model comparison verdict for a stated use case | [Deployment verdict](#deployment-verdict) |
| Identical splits (anti-cheat) | [Train/test split](#traintest-split): saved `split.csv` + id check in `evaluate.py` |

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

### Preparation steps (`src/data/prepare.py`)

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

Script: `src/data/explore.py`. Outputs are saved in `results/data/`.

![Class distribution](results/data/class_distribution.png)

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

Script: `src/data/preprocess.py`. Output: `data/processed/reviews_clean.csv` with columns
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

Script: `src/data/split.py`. Output: `data/processed/split.csv` (`id, split`), committed to the repo.

The split is created **once** and saved. Neither model splits the data itself: both load their data only through `load_split()` in `src/data/loader.py`, which joins `reviews_clean.csv` with `split.csv` on `id`. This guarantees that the baseline and the transformer are evaluated on exactly the same test reviews.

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

Script: `src/models/baseline.py`. Model file: `models/baseline.joblib` (git-ignored, rebuilt by the script).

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

Script: `src/models/transformer.py`.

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

Test predictions are saved to `results/transformer/predictions_test.csv` and evaluated together with the baseline in the Results section.

## Results

Script: `src/analysis/evaluate.py`. Both models are evaluated **once**, on the **same 2,250 test reviews**. The script checks that the transformer's saved predictions cover exactly the test ids from `split.csv` before computing any score. A "lazy" model that always predicts the majority class is included as a reference.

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

![Confusion matrices](results/evaluation/confusion_matrices.png)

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

**Does it help?** Script: `src/analysis/imbalance.py`. The same baseline (same data, same TF-IDF settings, same C = 3.0) is trained twice, with and without class weighting. Only that one setting differs. Output: `results/analysis/imbalance_comparison.csv`.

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

Script: `src/analysis/errors.py`. Outputs: `results/analysis/error_tags.csv` (error rates by review property) and `results/analysis/error_candidates.csv` (24 misclassified test reviews in 4 groups).

### Error rate by review property (test set)

Every test review was tagged with simple text properties (regex heuristics). A much higher error rate on a tag than on all reviews points to a systematic weakness rather than bad luck.

| Review property | Reviews | Baseline error | Transformer error |
|---|---|---|---|
| **All reviews** | 2,250 | 15.7% | 10.4% |
| Negation ("not", "never", "n't") | 972 | 24.4% | 14.1% |
| **Contrast ("but", "however", …)** | 617 | **30.5%** | **19.0%** |
| Very short (≤ 5 words) | 169 | 9.5% | 7.7% |
| Long (> 100 words) | 147 | 21.8% | 15.6% |
| Likely non-English | 177 | 8.5% | 6.8% |
| True label = negative | 467 | 19.3% | 7.7% |
| **True label = neutral** | 185 | **65.9%** | **53.0%** |
| True label = positive | 1,598 | 8.8% | 6.3% |

- **Contrast words roughly double the error rate for both models** (baseline 15.7% → 30.5%, transformer 10.4% → 19.0%). Reviews that praise and complain at the same time are hard for both.
- **Negation hurts the baseline more** (+8.7 points vs. +3.7 for the transformer): context helps the transformer read "not good" correctly, while bag-of-words only partly copes through bigrams.
- **Long reviews** are harder for both: more room for mixed points.
- **Two hypotheses from the exploratory analysis were not confirmed.** Very short reviews have a *lower* error rate than average (they are mostly clear positives such as "Love it"). Reviews tagged as likely non-English also have a lower error rate. The tag is a rough heuristic, and the non-English reviews in this sample are mostly short and clearly positive.

### Misclassified examples and hypotheses

| # | Review (shortened) | Stars / true | Baseline | Transformer | Hypothesis |
|---|---|---|---|---|---|
| 1 | *"Best Buy of 2020. Packaging was beyond! Tools felt sturdy and made of quality"* | 3★ neutral | positive | positive (0.99) | **Label noise.** The text is entirely positive, but the customer gave 3 stars. Both models read the text correctly; the star rating, not the model, is "wrong". No text model can predict this. |
| 2 | *"Broke. Broke after a few uses. Didn't even [last] the summer."* | 3★ neutral | negative | negative (0.96) | **Label noise in the other direction.** A clear complaint rated 3★. The customer may have been forgiving about the price. Again the text and the stars disagree. |
| 3 | *"Destroys Confidence, Obviously Fake. … The wig itself is very soft and looks great but once I put it on there was no way I could actually wear it…"* | 1★ negative | positive (0.48) | negative (1.00) | **Mixed sentiment, bag-of-words.** The baseline counts strong positive words ("very soft", "looks great") and they outweigh the complaint. The transformer reads the structure: the praise is a concession before "but", and the overall message is negative. |
| 4 | *"You need an adapter… while this product looks great there is no adapter… What is the point?"* | 2★ negative | positive (0.59) | negative (0.81) | **Negativity without negative words.** The complaint is expressed through a missing part and a rhetorical question ("What is the point?"), not through words like "bad". The only clearly sentiment-loaded phrase is "looks great", which misleads the baseline. |
| 5 | *"Na. Very soft an easy to manage"* | 5★ positive | positive (0.97) | neutral (0.50) | **Domain vocabulary + very short text.** In beauty products, "soft" is strong praise (hair, brushes). The baseline learned this from our training data. The pretrained transformer was never adapted to this domain, and with only 6 words (plus the meaningless title "Na") it is unsure (3★, 0.50). |
| 6 | *"Good for a cheap mascara. … This is not that. Leaves me looking like a raccoon within hours."* | 2★ negative | negative (0.70) | neutral (0.50) | **Misleading title + figurative language.** The title sounds positive, and the real complaint is a metaphor ("looking like a raccoon" = smudged mascara). The transformer averages a positive-sounding title and a negative-sounding body into "neutral". |
| 7 | *"Does not work. I'm giving this 3 because it was packaged nicely but the powder … just falls off I wouldn't recommend"* | 3★ neutral | negative | negative (0.67) | **Stars rate something else.** The customer explicitly says the product does not work and the 3 stars are for the packaging. The text is about the product, the stars partly about packaging, so the models (correctly) read a negative review. |
| 8 | *"Three Stars. unstable"* | 3★ neutral | positive (0.51) | negative (0.72) | **The leakage fix at work.** The auto-generated title "Three Stars" was removed from the model input, so the models only saw "unstable". That is genuinely too little to say "neutral". Before the fix, the title would have given the label away. |

### Systematic weakness

**Mixed and lukewarm reviews, which are mostly the neutral class, are the main systematic weakness of both models.**

- Reviews with contrast words ("but", "however") have about **twice the average error rate** for both models.
- Neutral is by far the worst class: **65.9%** (baseline) and **53.0%** (transformer) of true neutral reviews are misclassified.
- The transformer's most common error is **true neutral → predicted negative** (66 of 185). In the examples, many 3★ reviews describe real problems ("chemical burn", "broke", "does not work"), so they read as negative.

Two causes overlap:

1. **The text is genuinely mixed** (examples 3, 4, 6): the model has to weigh praise against complaints. Context (the transformer) helps but does not solve it.
2. **The star rating does not match the text** (examples 1, 2, 7): 3★ is often given for reasons not in the text (forgiving customers, price, packaging). Group A shows the transformer at 0.96–0.99 confidence on reviews whose text clearly contradicts the label. Part of the "neutral" error is **label noise**, which caps what any text model can reach on this class.

**Transformer-specific weakness:** very short reviews built on **domain-specific vocabulary** ("soft", example 5). The baseline learns the domain from our training data, while the pretrained transformer does not. This is the main argument for fine-tuning it on in-domain data.

## Deployment verdict

### The trade-off in numbers (test set)

| | TF-IDF + LogReg | Transformer | Winner |
|---|---|---|---|
| Macro F1 | 0.678 | **0.763** | Transformer (+0.085) |
| Negative recall (unhappy customers found) | 0.807 → misses ~90 of 467 | **0.923** → misses ~36 of 467 | Transformer |
| Neutral F1 | 0.326 | **0.463** | Transformer, but both weak |
| Opposite-pole errors (neg ↔ pos) | 92 | **32** | Transformer |
| Speed, one message at a time | **0.19 ms** (CPU) | 11.9 ms (GPU) | Baseline (~60×) |
| Speed, batch | **0.016 ms** (CPU) | 19.2 ms (GPU) | Baseline (~1,200×) |
| Model size | **1.8 MB** | 638 MB | Baseline (~350×) |
| Hardware | **any CPU** | GPU recommended | Baseline |
| Explainability | **readable word weights** | black box | Baseline |
| Adapts to our domain | **yes** (trained on our data) | no (pretrained only) | Baseline |

### Use case 1: real-time customer-support triage (main use case)

*Scenario:* an online beauty store routes incoming customer messages. Messages classified as **negative** go straight to a support agent's priority queue. The goal is to catch unhappy customers before they leave.

**Recommendation: the transformer.**

- **The metric that matters is negative recall**, because a missed unhappy customer is the expensive mistake. On the test set the transformer misses about 36 of 467 negative reviews; the baseline misses about 90, **2.5× as many**.
- **Its speed is good enough.** 11.9 ms per message means about 80 messages per second on one Apple M4 GPU. A store receives far fewer support messages than that, and 12 ms is invisible to a human. The baseline's 0.19 ms is much faster, but the extra speed buys nothing here.
- **Fewer embarrassing mistakes.** The transformer confuses negative and positive 32 times vs. 92 for the baseline, so a furious customer is rarely routed as happy.
- **Cost:** it needs a server with ~1 GB of memory, ideally a GPU. One-at-a-time CPU latency was not measured and should be checked before deployment if no GPU is available.

### Use case 2: offline weekly sentiment reporting

*Scenario:* every week, all new reviews are classified to track the share of negative/neutral/positive reviews per product.

**Recommendation: the transformer as well.** Speed does not matter overnight: 50,000 reviews take roughly 10–16 minutes on one M4 GPU. The higher quality in every class gives more trustworthy trends.

### When the baseline is the better choice

- **Very high volume or tight budget:** millions of texts per hour, or no GPU available. The baseline handles ~5,000 messages per second on a plain CPU at 1.8 MB.
- **Explainability is required:** e.g. showing a support lead *why* a message was flagged ("refund", "not worth").
- **As a fallback:** if the transformer service is down, the baseline keeps triage running at reduced quality.

### Caveats for any deployment

- **Do not automate decisions on "neutral".** Even the transformer is right on fewer than half of its neutral predictions (precision 0.455). Neutral should mean "look at it", not trigger an action.
- **Part of the remaining error is label noise** (3★ reviews whose text is clearly positive or negative), so the real-world quality on clear-cut messages is likely better than the neutral numbers suggest.
- **Domain gap:** the transformer was never adapted to beauty-product language (e.g. "soft" = praise). Fine-tuning it on in-domain reviews is the most promising next step to improve it further.
- **Domain of the data:** both models were evaluated on product reviews. Support messages differ in style, so a small labelled sample of real support messages should be checked before going live.

## How to reproduce

Requirements: Python 3.12, macOS (Apple Silicon) or Linux.

```bash
# 1. Environment
/opt/homebrew/bin/python3.12 -m venv .venv   # or: python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt               # exact versions: requirements-lock.txt

# 2. Download the raw data (not included in the repo, ~hundreds of MB)
mkdir -p data/raw
curl -L -o data/raw/All_Beauty.jsonl \
  https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl

# 3. Prepare the dataset
python -m src.data.prepare

# 4. Explore the data (charts and tables go to results/data/)
python -m src.data.explore

# 5. Clean the text (one version per model)
python -m src.data.preprocess

# 6. Create the fixed train/validation/test split
python -m src.data.split

# 7. Train the TF-IDF baseline
python -m src.models.baseline

# 8. Run the pretrained transformer (downloads the model once, ~670 MB)
python -m src.models.transformer

# 9. Evaluate both models on the test set
python -m src.analysis.evaluate

# 10. Check the effect of class weighting
python -m src.analysis.imbalance

# 11. Error analysis
python -m src.analysis.errors
```

Run the scripts as modules (`python -m ...`) from the project root, in this order. All file paths are defined once in `src/paths.py`. Re-running `src.data.split` must reproduce the same `split.csv` (md5 `1161105daee7d91717b83462e0fd4b0c`). Scores are deterministic (fixed seed 42); speed measurements depend on the hardware.

## Project structure

```
review-sentiment/
├── data/
│   ├── raw/            # original Amazon file (git-ignored)
│   └── processed/      # reviews.csv, reviews_clean.csv, split.csv
├── src/
│   ├── paths.py           # every input/output path, in one place
│   ├── data/
│   │   ├── prepare.py     # Step 1: load, label, deduplicate, sample
│   │   ├── explore.py     # Step 2: class distribution, lengths, text quality
│   │   ├── preprocess.py  # Step 3: model-specific text cleaning
│   │   ├── split.py       # Step 4: fixed, stratified train/validation/test split
│   │   └── loader.py      # load_split(): the only way models load data
│   ├── models/
│   │   ├── baseline.py    # Step 5: TF-IDF + Logistic Regression
│   │   └── transformer.py # Step 6: pretrained transformer predictions
│   └── analysis/
│       ├── evaluate.py    # Step 7: both models on the same test set
│       ├── imbalance.py   # Step 8: baseline with vs. without class weighting
│       └── errors.py      # Step 9: error rates by property + examples
├── models/                # trained models (git-ignored)
├── results/               # one folder per stage, mirroring src/
│   ├── data/              # class_distribution.csv/.png, length_by_class.csv, split_summary.csv
│   ├── baseline/          # tuning.csv, top_features.csv, info.json
│   ├── transformer/       # mapping.csv, predictions_validation.csv, predictions_test.csv, info.json
│   ├── evaluation/        # comparison.csv, metrics_per_class.csv, confusion_matrices.png, test_predictions_both.csv
│   └── analysis/          # imbalance_comparison.csv, error_tags.csv, error_candidates.csv
├── requirements.txt
├── requirements-lock.txt
└── README.md
```