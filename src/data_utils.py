"""
Shared data loading for ALL models.

Both the baseline and the transformer load their data ONLY through load_split(),
so they are guaranteed to see exactly the same reviews in each split.
"""

from pathlib import Path

import pandas as pd

CLEAN_FILE = Path("data/processed/reviews_clean.csv")
SPLIT_FILE = Path("data/processed/split.csv")
LABEL_ORDER = ["negative", "neutral", "positive"]


def load_split(name: str) -> pd.DataFrame:
    """
    Return the reviews of one split: "train", "validation" or "test".
    Columns: id, rating, label, review, text_tfidf, text_transformer, split
    """
    if name not in {"train", "validation", "test"}:
        raise ValueError(f"unknown split: {name!r}")

    reviews = pd.read_csv(CLEAN_FILE)
    split = pd.read_csv(SPLIT_FILE)
    df = reviews.merge(split, on="id", how="inner")
    return df[df["split"] == name].sort_values("id").reset_index(drop=True)