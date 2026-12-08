"""
Load raw Amazon reviews, build 3-class labels, take a fixed sample.

Input : data/raw/All_Beauty.jsonl   (Amazon Reviews 2023, McAuley Lab)
Output: data/processed/reviews.csv  (id, rating, label, title, text, review)
"""

import json
from pathlib import Path

import pandas as pd

RAW_FILE = Path("data/raw/All_Beauty.jsonl")
OUT_FILE = Path("data/processed/reviews.csv")
SAMPLE_SIZE = 15_000
SEED = 42


def rating_to_label(rating: float) -> str:
    """1-2 stars -> negative, 3 -> neutral, 4-5 -> positive."""
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"


def load_reviews(path: Path) -> pd.DataFrame:
    """Read the JSON Lines file one line at a time, keeping only the fields we need."""
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append(
                {
                    "rating": r.get("rating"),
                    "title": r.get("title") or "",
                    "text": r.get("text") or "",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    df = load_reviews(RAW_FILE)
    print(f"Loaded:                    {len(df):>8,} reviews")

    # Combine title + text: titles often carry strong sentiment ("Total waste of money")
    df["title"] = df["title"].str.strip()
    df["text"] = df["text"].str.strip()
    df["review"] = df.apply(
        lambda r: f"{r['title']}. {r['text']}" if r["title"] and r["text"] else r["title"] or r["text"],
        axis=1,
    )

    # Drop rows without a valid rating or without any text
    df = df[df["rating"].between(1, 5)]
    df = df[df["review"].str.len() > 0]
    print(f"After dropping empty:      {len(df):>8,}")

    # Drop exact duplicate reviews (the same review can appear under product variants).
    # Otherwise a copy could land in train and its twin in test = data leakage.
    df = df.drop_duplicates(subset="review")
    print(f"After dropping duplicates: {len(df):>8,}")

    df["label"] = df["rating"].apply(rating_to_label)

    # Random sample with a fixed seed. NOT balanced on purpose:
    # we keep the natural class distribution so the imbalance is real.
    df = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=SEED).reset_index(drop=True)

    # Stable id for every review: Step 4's split file will refer to these ids
    df.insert(0, "id", [f"r{i:05d}" for i in range(len(df))])
    df = df[["id", "rating", "label", "title", "text", "review"]]

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)

    print(f"Saved sample:              {len(df):>8,} -> {OUT_FILE}\n")
    print("Stars:")
    print(df["rating"].value_counts().sort_index().to_string(), "\n")
    print("Labels:")
    counts = df["label"].value_counts()
    print(pd.DataFrame({"count": counts, "share": (counts / len(df) * 100).round(1).astype(str) + "%"}).to_string())


if __name__ == "__main__":
    main()