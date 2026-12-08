"""
Create ONE fixed train / validation / test split and save it to a file.

Input : data/processed/reviews_clean.csv
Output: data/processed/split.csv           (id, split)   <- committed to git
        results/split_summary.csv          (class counts + shares per split)

Anti-cheat rule: both models must be trained/evaluated on the exact same split.
So the split is made ONCE here and saved. The baseline and the transformer never
split the data themselves - they only read split.csv (through data_utils.load_split).

  train      70%  -> the baseline learns from it
  validation 15%  -> used to choose settings (e.g. regularisation strength)
  test       15%  -> touched only at the very end, by BOTH models, for the final comparison
"""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

IN_FILE = Path("data/processed/reviews_clean.csv")
SPLIT_FILE = Path("data/processed/split.csv")
SUMMARY_FILE = Path("results/split_summary.csv")
LABEL_ORDER = ["negative", "neutral", "positive"]
SPLIT_ORDER = ["train", "validation", "test"]
SEED = 42


def main() -> None:
    df = pd.read_csv(IN_FILE, usecols=["id", "label"])
    print(f"Loaded {len(df):,} reviews")

    #    Split off the test set: 15% of all reviews.
    #    stratify=label -> each part keeps the same class shares (71/21/8).
    #    Without it, bad luck could leave the test set with very few neutral reviews.
    rest, test = train_test_split(
        df, test_size=0.15, stratify=df["label"], random_state=SEED
    )

    #    Split the rest into train and validation.
    #    validation must be 15% of ALL reviews = 0.15 / 0.85 of the remaining 85%.
    train, val = train_test_split(
        rest, test_size=0.15 / 0.85, stratify=rest["label"], random_state=SEED
    )

    split = pd.concat([
        train.assign(split="train"),
        val.assign(split="validation"),
        test.assign(split="test"),
    ])[["id", "split"]].sort_values("id").reset_index(drop=True)

    # ─── Safety checks ─────────────────────────────────────────────────────
    assert split["id"].is_unique, "a review appears in more than one split"
    assert set(split["id"]) == set(df["id"]), "some reviews are missing from the split"
    print("Checks: every review is in exactly one split ✅")

    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_FILE, index=False)

    # Fingerprint of the split file: if anything changes, this changes.
    # Put it in the README as proof that both models used this exact file.
    md5 = hashlib.md5(SPLIT_FILE.read_bytes()).hexdigest()
    print(f"Saved {SPLIT_FILE}  (md5: {md5})")

    # ─── Summary: sizes and class shares per split ─────────────────────────
    merged = df.merge(split, on="id")
    counts = pd.crosstab(merged["split"], merged["label"]).reindex(index=SPLIT_ORDER, columns=LABEL_ORDER)
    shares = (counts.div(counts.sum(axis=1), axis=0) * 100).round(1)

    summary = counts.copy()
    summary["total"] = counts.sum(axis=1)
    for label in LABEL_ORDER:
        summary[f"{label} %"] = shares[label]

    print("\n=== Split summary ===")
    print(summary.to_string())

    SUMMARY_FILE.parent.mkdir(exist_ok=True)
    summary.to_csv(SUMMARY_FILE)
    print(f"\nSaved {SUMMARY_FILE}")


if __name__ == "__main__":
    main()