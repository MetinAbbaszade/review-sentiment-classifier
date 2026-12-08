"""
Does the class-imbalance handling actually help?

Trains the SAME baseline twice - identical data, identical settings (same C) -
with ONE difference: class_weight="balanced" vs. no class weighting.
Then compares per-class precision / recall / F1 on validation and test.

Output: results/analysis/imbalance_comparison.csv
"""

import json

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.data.loader import LABEL_ORDER, load_split
from src.models.baseline import build_pipeline
from src.paths import BASELINE_INFO, rel
from src.paths import RESULTS_ANALYSIS as RESULTS


def main() -> None:
    train = load_split("train")
    splits = {"validation": load_split("validation"), "test": load_split("test")}

    best_C = json.loads(BASELINE_INFO.read_text())["best_C"]
    print(f"C = {best_C}")

    rows = []
    for weighting in ["balanced", None]:
        model = build_pipeline(best_C)
        # Change ONE setting inside the pipeline: "<step name>__<parameter>"
        model.set_params(clf__class_weight=weighting)
        model.fit(train["text_tfidf"], train["label"])
        name = "balanced" if weighting else "none"

        for split_name, df in splits.items():
            pred = model.predict(df["text_tfidf"])
            p, r, f, _ = precision_recall_fscore_support(df["label"], pred, labels=LABEL_ORDER, zero_division=0)
            n_predicted = pd.Series(pred).value_counts().reindex(LABEL_ORDER, fill_value=0)
            rows.append({
                "split": split_name,
                "class_weight": name,
                "macro_f1": f1_score(df["label"], pred, average="macro"),
                "accuracy": accuracy_score(df["label"], pred),
                **{f"recall_{c}": v for c, v in zip(LABEL_ORDER, r)},
                **{f"precision_{c}": v for c, v in zip(LABEL_ORDER, p)},
                **{f"f1_{c}": v for c, v in zip(LABEL_ORDER, f)},
                **{f"n_predicted_{c}": int(v) for c, v in n_predicted.items()},
            })

    result = pd.DataFrame(rows).round(3)
    RESULTS.mkdir(parents=True, exist_ok=True)
    result.to_csv(RESULTS / "imbalance_comparison.csv", index=False)

    for split_name in splits:
        part = result[result["split"] == split_name].set_index("class_weight")
        true_counts = splits[split_name]["label"].value_counts().reindex(LABEL_ORDER)
        print(f"\n=== {split_name.upper()} ({len(splits[split_name]):,} reviews) ===")
        table = pd.DataFrame({
            "none": part.loc["none"], "balanced": part.loc["balanced"],
        }).drop(index="split")
        table["change"] = (table["balanced"].astype(float) - table["none"].astype(float)).round(3)
        print(table.to_string())
        print(f"(true counts: {', '.join(f'{c} {n}' for c, n in true_counts.items())})")

    print(f"\nSaved: {rel(RESULTS / 'imbalance_comparison.csv')}")


if __name__ == "__main__":
    main()