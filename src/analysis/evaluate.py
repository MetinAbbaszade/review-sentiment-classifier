"""
Evaluate BOTH models on the SAME test set - the final, one-time comparison.

Input : models/baseline.joblib
        results/transformer/predictions_test.csv
        results/baseline/info.json, results/transformer/info.json
        test split (via src.data.loader.load_split)
Output: results/evaluation/metrics_per_class.csv      precision / recall / F1 per class, per model
        results/evaluation/comparison.csv             headline table: quality + cost
        results/evaluation/confusion_matrices.png     where each model makes its mistakes
        results/evaluation/test_predictions_both.csv  every test review with both predictions

Anti-cheat: the script checks that the transformer's predictions cover EXACTLY the same
test ids as the split file before computing any score.
"""

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from src.data.loader import LABEL_ORDER, load_split
from src.paths import (BASELINE_INFO, MODEL_FILE, TEST_PREDICTIONS_BOTH, TRANSFORMER_INFO,
                       TRANSFORMER_PRED_TEST)
from src.paths import RESULTS_EVAL as RESULTS


def per_class_metrics(model_name: str, y_true, y_pred) -> pd.DataFrame:
    """One row per class: precision, recall, F1, support."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABEL_ORDER, zero_division=0)
    return pd.DataFrame({"model": model_name, "class": LABEL_ORDER,
                         "precision": p, "recall": r, "f1": f, "support": s}).round(3)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    test = load_split("test")
    print(f"Test set: {len(test):,} reviews")

    # ─── Baseline: predict the test set now ────────────────────────────
    baseline = joblib.load(MODEL_FILE)
    test["baseline_pred"] = baseline.predict(test["text_tfidf"])
    proba = baseline.predict_proba(test["text_tfidf"])
    for i, cls in enumerate(baseline.classes_):
        test[f"baseline_p_{cls}"] = proba[:, i].round(4)

    # Baseline speed one review at a time (same 100 reviews idea as the transformer)
    sample = test["text_tfidf"].head(100).tolist()
    t0 = time.perf_counter()
    for text in sample:
        baseline.predict([text])
    baseline_ms_single = (time.perf_counter() - t0) / len(sample) * 1000

    # ─── Transformer: read the saved test predictions ──────────────────
    tr = pd.read_csv(TRANSFORMER_PRED_TEST)

    # Anti-cheat check: exactly the same test reviews, nothing more, nothing less
    assert set(tr["id"]) == set(test["id"]) and len(tr) == len(test), \
        "transformer predictions do not match the test split!"
    print("Check: both models are evaluated on exactly the same test ids ✅")

    tr = tr.rename(columns={"pred": "transformer_pred", "p_negative": "transformer_p_negative",
                            "p_neutral": "transformer_p_neutral", "p_positive": "transformer_p_positive",
                            "pred_stars": "transformer_stars"})
    keep = ["id", "transformer_pred", "transformer_stars",
            "transformer_p_negative", "transformer_p_neutral", "transformer_p_positive"]
    test = test.merge(tr[keep], on="id", how="left")

    # Lazy reference: always predict the majority class
    majority = test["label"].mode()[0]
    test["lazy_pred"] = majority

    # ─── Per-class metrics ─────────────────────────────────────────────
    models = {"lazy (always positive)": "lazy_pred",
              "TF-IDF + LogReg": "baseline_pred",
              "Transformer (nlptown)": "transformer_pred"}
    per_class = pd.concat([per_class_metrics(name, test["label"], test[col]) for name, col in models.items()])
    per_class.to_csv(RESULTS / "metrics_per_class.csv", index=False)

    print("\n=== Per-class metrics on the TEST set ===")
    for name in models:
        print(f"\n{name}")
        print(per_class[per_class["model"] == name].drop(columns="model").to_string(index=False))

    # ─── Headline comparison: quality + cost ───────────────────────────
    b_info = json.loads(BASELINE_INFO.read_text())
    t_info = json.loads(TRANSFORMER_INFO.read_text())

    rows = []
    for name, col in models.items():
        f1s = f1_score(test["label"], test[col], labels=LABEL_ORDER, average=None, zero_division=0)
        rows.append({
            "model": name,
            "macro_f1": f1_score(test["label"], test[col], average="macro", zero_division=0),
            **{f"f1_{lab}": f for lab, f in zip(LABEL_ORDER, f1s)},
            "accuracy": accuracy_score(test["label"], test[col]),
        })
    comparison = pd.DataFrame(rows).round(3)

    cost = {
        "TF-IDF + LogReg": {"ms_per_review_batch": b_info["ms_per_review"],
                            "ms_per_review_single": round(baseline_ms_single, 3),
                            "model_size_mb": b_info["model_size_mb"],
                            "train_seconds": b_info["train_seconds"], "device": b_info["device"]},
        "Transformer (nlptown)": {"ms_per_review_batch": t_info["ms_per_review_batch"],
                                  "ms_per_review_single": t_info["ms_per_review_single"],
                                  "model_size_mb": t_info["model_size_mb"],
                                  "train_seconds": 0, "device": t_info["device"]},
    }
    comparison = comparison.merge(
        pd.DataFrame.from_dict(cost, orient="index").rename_axis("model").reset_index(),
        on="model", how="left")
    comparison.to_csv(RESULTS / "comparison.csv", index=False)

    print("\n=== Headline comparison (TEST set) ===")
    print(comparison.to_string(index=False))

    # ─── Confusion matrices: which classes get mixed up? ───────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, col) in zip(axes, [("TF-IDF + LogReg", "baseline_pred"),
                                      ("Transformer (nlptown)", "transformer_pred")]):
        cm = confusion_matrix(test["label"], test[col], labels=LABEL_ORDER)
        ConfusionMatrixDisplay(cm, display_labels=LABEL_ORDER).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}\nmacro F1 = {f1_score(test['label'], test[col], average='macro'):.3f}")
        print(f"\nConfusion matrix - {name} (rows = true, columns = predicted)")
        print(pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER).to_string())
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrices.png", dpi=150)

    # ─── Agreement + file for error analysis ──────────────────
    both_right = ((test["baseline_pred"] == test["label"]) & (test["transformer_pred"] == test["label"])).sum()
    only_tr = ((test["baseline_pred"] != test["label"]) & (test["transformer_pred"] == test["label"])).sum()
    only_bl = ((test["baseline_pred"] == test["label"]) & (test["transformer_pred"] != test["label"])).sum()
    both_wrong = ((test["baseline_pred"] != test["label"]) & (test["transformer_pred"] != test["label"])).sum()
    print("\n=== Who gets what right? (TEST set) ===")
    print(f"Both right:              {both_right:>5,}")
    print(f"Only transformer right:  {only_tr:>5,}")
    print(f"Only baseline right:     {only_bl:>5,}")
    print(f"Both wrong:              {both_wrong:>5,}")

    cols = ["id", "rating", "label", "baseline_pred", "transformer_pred", "transformer_stars",
            *[f"baseline_p_{c}" for c in LABEL_ORDER],
            "transformer_p_negative", "transformer_p_neutral", "transformer_p_positive", "review"]
    test[cols].to_csv(TEST_PREDICTIONS_BOTH, index=False)

    print("\nSaved: results/evaluation/metrics_per_class.csv, comparison.csv, confusion_matrices.png, "
          "test_predictions_both.csv")


if __name__ == "__main__":
    main()