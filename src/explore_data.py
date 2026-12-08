"""
Explore the prepared reviews before building any model.

Input : data/processed/reviews.csv 
Output: results/class_distribution.csv
        results/class_distribution.png
        results/length_by_class.csv


PRACTICE VERSION
----------------
Every "TODO" is pandas code for YOU to write (WHAT = business logic, HINT = pandas concept).
New concepts in this step: read_csv, groupby, .str.split, .str.contains, mean of True/False.
The chart code (matplotlib) is already written for you.
Run:  python src/explore_data.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd

IN_FILE = Path("data/processed/reviews.csv")
RESULTS = Path("results")
LABEL_ORDER = ["negative", "neutral", "positive"]
SEED = 42


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    # Load the prepared reviews and confirm the size (expected: 15,000 rows, 6 columns)
    df = pd.read_csv(IN_FILE)
    print(f"Loaded {IN_FILE}: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # Some titles/texts were empty strings. A CSV can't tell "" apart from
    # "nothing", so pandas reads them back as NaN (missing). Turn them back into "".
    df[["title", "text"]] = df[["title", "text"]].fillna("")


    # ─── Class distribution ────────────────────────────────────────────
    counts = df["label"].value_counts().reindex(LABEL_ORDER)
    dist = pd.DataFrame({
        "count": counts,
        "share": (counts / len(df) * 100).round(1),
    })
    print(dist.to_string())
    dist.to_csv(RESULTS / "class_distribution.csv")  


    majority = dist["share"].idxmax()
    print(f"\nLazy baseline: always predicting '{majority}' gives "
          f"{dist['share'].max()}% accuracy -> every real model must beat this.")


    # Chart: bar chart of the class counts
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(dist.index, dist["count"], color=["#d9534f", "#f0ad4e", "#5cb85c"])
    for i, (c, s) in enumerate(zip(dist["count"], dist["share"])):
        ax.text(i, c, f"{c:,}\n({s}%)", ha="center", va="bottom")
    ax.set_title("Class distribution (15,000 Amazon reviews)")
    ax.set_ylabel("Number of reviews")
    ax.set_ylim(0, dist["count"].max() * 1.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "class_distribution.png", dpi=150)
    print(f"Saved chart -> {RESULTS / 'class_distribution.png'}")


    # ─── Review length per class ───────────────────────────────────────
    df["n_words"] = df["review"].str.split().str.len()

    length_stats = (
        df.groupby("label")["n_words"]
        .agg(["mean", "median", "min", "max"])
        .round(1)
        .reindex(LABEL_ORDER)
    )
    print(length_stats.to_string())
    length_stats.to_csv(RESULTS / "length_by_class.csv")


    # ─── How much "dirt" is in the text? ───────────────────────────────
    has_html = df["review"].str.contains("<br", regex=False)
    print(f"Reviews containing HTML (<br):   {has_html.sum():>6,}  ({has_html.mean() * 100:.1f}%)")


    is_short = df["n_words"] <= 3
    print(f"Very short reviews (<= 3 words): {is_short.sum():>6,}  ({is_short.mean() * 100:.1f}%)")
    print("Very short reviews per class:")
    print(df[is_short]["label"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_string())

    # ─── Look at real examples ─────────────────────────────────────────
    for label in LABEL_ORDER:
        print(f"\n--- {label} ---")
        sample = df[df["label"] == label].sample(n=3, random_state=SEED)
        for _, row in sample.iterrows():
            print(f"[{row['rating']:.0f}★] {row['review'][:200]}")


if __name__ == "__main__":
    main()