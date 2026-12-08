"""
Classical baseline = TF-IDF + Logistic Regression.

Input : train + validation splits (via src.data.loader.load_split), column text_tfidf
Output: models/baseline.joblib             trained pipeline (TF-IDF + classifier)
        results/baseline/tuning.csv        validation scores for every C tried
        results/baseline/top_features.csv  strongest words/bigrams per class
        results/baseline/info.json         settings, training time, speed, size

The TEST split is NOT used here.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.data.loader import LABEL_ORDER, load_split
from src.paths import BASELINE_INFO, MODEL_FILE, rel
from src.paths import RESULTS_BASELINE as RESULTS
SEED = 42
C_VALUES = [0.1, 0.3, 1.0, 3.0, 10.0]   # regularisation strength to try (small C = simpler model)


def build_pipeline(C: float) -> Pipeline:
    """TF-IDF features -> Logistic Regression, packed into one object."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),   # single words AND word pairs ("not good", "waste money")
            min_df=2,             # ignore words/pairs that appear in only 1 review (typos, noise)
            max_df=0.95,          # ignore terms in >95% of reviews (carry no information)
            sublinear_tf=True,    # 1 + log(count): saying "great" 5x isn't 5x more positive
        )),
        ("clf", LogisticRegression(
            C=C,
            class_weight="balanced",  # imbalance handling: mistakes on rare classes cost more
            max_iter=2000,
            random_state=SEED,
        )),
    ])


def main() -> None:
    train = load_split("train")
    val = load_split("validation")
    print(f"Train: {len(train):,} reviews | Validation: {len(val):,} reviews")

    # ─── 1. Choose C on the validation set ────────────────────────────────
    print("\n=== Tuning C on validation (metric: macro F1) ===")
    rows = []
    for C in C_VALUES:
        model = build_pipeline(C).fit(train["text_tfidf"], train["label"])
        pred = model.predict(val["text_tfidf"])
        f1_per_class = f1_score(val["label"], pred, labels=LABEL_ORDER, average=None)
        row = {
            "C": C,
            "macro_f1": f1_score(val["label"], pred, average="macro"),
            **{f"f1_{lab}": f for lab, f in zip(LABEL_ORDER, f1_per_class)},
            "accuracy": (pred == val["label"]).mean(),
        }
        rows.append(row)
        print(f"C={C:<5}  macro F1={row['macro_f1']:.3f}  "
              f"(neg {row['f1_negative']:.3f} | neu {row['f1_neutral']:.3f} | pos {row['f1_positive']:.3f})")

    tuning = pd.DataFrame(rows).round(4)
    RESULTS.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(RESULTS / "tuning.csv", index=False)
    best_C = float(tuning.loc[tuning["macro_f1"].idxmax(), "C"])
    print(f"\nBest C = {best_C}")

    # ─── 2. Train the final model with the best C (on train only) ─────────
    model = build_pipeline(best_C)
    t0 = time.perf_counter()
    model.fit(train["text_tfidf"], train["label"])
    train_seconds = time.perf_counter() - t0

    # ─── 3. Validation report for the chosen model ────────────────────────
    t0 = time.perf_counter()
    val_pred = model.predict(val["text_tfidf"])
    ms_per_review = (time.perf_counter() - t0) / len(val) * 1000

    print("\n=== Validation report (chosen model) ===")
    print(classification_report(val["label"], val_pred, labels=LABEL_ORDER, digits=3))

    # ─── 4. Save the model and measure its size ───────────────────────────
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    size_mb = MODEL_FILE.stat().st_size / 1024 / 1024

    vocab_size = len(model.named_steps["tfidf"].vocabulary_)
    info = {
        "model": "TF-IDF (1-2 grams) + LogisticRegression",
        "best_C": best_C,
        "class_weight": "balanced",
        "vocabulary_size": vocab_size,
        "train_seconds": round(train_seconds, 2),
        "ms_per_review": round(ms_per_review, 4),
        "model_size_mb": round(size_mb, 2),
        "device": "CPU",
    }
    BASELINE_INFO.write_text(json.dumps(info, indent=2))

    print("=== Cost ===")
    print(f"Vocabulary (features): {vocab_size:,}")
    print(f"Training time:         {train_seconds:.2f} s")
    print(f"Prediction speed:      {ms_per_review:.4f} ms per review (CPU, batch)")
    print(f"Model size:            {size_mb:.2f} MB -> {rel(MODEL_FILE)}")

    # ─── Explainability: which words push towards each class? ──────────
    # Logistic Regression learns one weight per word per class.
    # Big positive weight = this word is strong evidence FOR that class.
    feature_names = np.array(model.named_steps["tfidf"].get_feature_names_out())
    clf = model.named_steps["clf"]
    top_rows = []
    print("\n=== Top 10 words/bigrams per class ===")
    for i, label in enumerate(clf.classes_):
        top = np.argsort(clf.coef_[i])[::-1][:10]
        words = feature_names[top]
        print(f"{label:<9}: {', '.join(words)}")
        for rank, (w, c) in enumerate(zip(words, clf.coef_[i][top]), start=1):
            top_rows.append({"class": label, "rank": rank, "feature": w, "weight": round(float(c), 3)})
    pd.DataFrame(top_rows).to_csv(RESULTS / "top_features.csv", index=False)

    print(f"\nSaved: {rel(MODEL_FILE)}, results/baseline/tuning.csv, "
          f"results/baseline/top_features.csv, results/baseline/info.json")


if __name__ == "__main__":
    main()