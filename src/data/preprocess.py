"""
Clean the review text - differently for each model.

Input : data/processed/reviews.csv
Output: data/processed/reviews_clean.csv  (id, rating, label, review, text_tfidf, text_transformer)

Why two cleaned versions?
  - TF-IDF only counts words, so it benefits from normalising text
    (lowercase, one spelling per word, negations kept as the word "not").
  - A transformer was pretrained on natural text. Case, punctuation and "n't" carry meaning
    for it, so we only remove real noise (HTML, URLs) and keep everything else.

What we deliberately do NOT do (and why):
  - Remove stop words: standard lists contain "not", "no", "never" -> destroys negation.
  - Remove all punctuation for the transformer: "!" and "?" carry sentiment.
  - Stemming/lemmatisation: little gain for TF-IDF with bigrams; keeps the pipeline simple.
"""

import html
import re

import pandas as pd

from src.paths import CLEAN_FILE as OUT_FILE
from src.paths import REVIEWS_FILE as IN_FILE
from src.paths import rel

# Pre-compiled patterns (compile once, use 15,000 times)
HTML_TAG = re.compile(r"<[^>]+>")                 # <br />, <b>, </p>, ...
URL = re.compile(r"https?://\S+|www\.\S+")        # http://..., https://..., www....
TITLE_ARTIFACT = re.compile(r"([?!])\.(?=\s)")    # "life?. Arrived" -> "life? Arrived"
WHITESPACE = re.compile(r"\s+")                   # many spaces/newlines -> one space
# Amazon auto-generated titles ("Five Stars", "One Star") literally contain the rating
# = label leakage. They are removed from the model inputs (the original `review` is kept).
AUTO_STAR_TITLE = re.compile(r"(?i)^(one|two|three|four|five) stars?$")


def clean_common(text: str) -> str:
    """Noise removal used by BOTH models: HTML, URLs, title artifact, extra whitespace."""
    text = html.unescape(text)            # "&amp;" -> "&", "&#39;" -> "'"
    text = HTML_TAG.sub(" ", text)        # tags -> space (so words on both sides don't merge)
    text = URL.sub(" ", text)
    text = TITLE_ARTIFACT.sub(r"\1", text)
    text = WHITESPACE.sub(" ", text).strip()
    return text


def clean_for_transformer(text: str) -> str:
    """Transformer: only remove noise. Keep case, punctuation, emojis, contractions."""
    return clean_common(text)


def clean_for_tfidf(text: str) -> str:
    """TF-IDF: noise removal + normalisation so the same word is always the same column."""
    text = clean_common(text)
    text = text.lower()                              # "Great" and "great" -> one column
    text = text.replace("’", "'").replace("‘", "'")  # curly ’ -> straight ' ("don’t" = "don't")
    # Keep negation as a real word. TF-IDF's tokenizer would split "don't" into "don" + "t"
    # and drop the "t" -> the negation would be lost. "do not" keeps "not" as a feature,
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)            # don't -> do not, isn't -> is not
    text = WHITESPACE.sub(" ", text).strip()
    return text


def main() -> None:
    df = pd.read_csv(IN_FILE)
    df[["title", "text", "review"]] = df[["title", "text", "review"]].fillna("")
    print(f"Loaded {len(df):,} reviews")

    # Remove auto-generated star titles from the model input (label leakage).
    # Such reviews keep only their text; all other reviews keep "Title. Text".
    auto_title = df["title"].str.strip().str.match(AUTO_STAR_TITLE)
    model_input = df["review"].where(~auto_title, df["text"])
    print(f"Auto-generated star titles removed: {auto_title.sum():,} ({auto_title.mean() * 100:.1f}%)")

    df["text_transformer"] = model_input.apply(clean_for_transformer)
    df["text_tfidf"] = model_input.apply(clean_for_tfidf)

    # Did cleaning leave any review empty (e.g. only "<br />", or only a "Five Stars" title)?
    empty = (df["text_transformer"].str.len() == 0) | (df["text_tfidf"].str.len() == 0)
    print(f"Empty after cleaning: {empty.sum()} -> dropped")
    df = df[~empty].reset_index(drop=True)

    # Safety check: no star phrase may survive in the model inputs
    leftover = df["text_tfidf"].str.contains(r"\b(?:one|two|three|four|five) stars?\b", regex=True).sum()
    print(f"Model inputs still containing 'N star(s)': {leftover:,}")

    # Before/after checks
    html_before = df["review"].str.contains("<br", regex=False).sum()
    html_after = df["text_transformer"].str.contains("<br", regex=False).sum()
    print(f"Reviews with HTML:    before {html_before:,} -> after {html_after:,}")
    contractions = df["review"].str.contains(r"n['’]t\b", regex=True).sum()
    print(f"Reviews with n't negations turned into 'not' for TF-IDF: {contractions:,}")

    # Show a few real before/after examples (reviews that had HTML or a negation)
    print("\n=== Examples ===")
    examples = df[df["review"].str.contains(r"<br|n['’]t\b", regex=True)].head(3)
    for _, row in examples.iterrows():
        print(f"\n[{row['label']}]")
        print(f"  original    : {row['review'][:160]}")
        print(f"  transformer : {row['text_transformer'][:160]}")
        print(f"  tfidf       : {row['text_tfidf'][:160]}")

    df = df[["id", "rating", "label", "review", "text_tfidf", "text_transformer"]]
    df.to_csv(OUT_FILE, index=False)
    print(f"\nSaved {len(df):,} reviews -> {rel(OUT_FILE)}")


if __name__ == "__main__":
    main()