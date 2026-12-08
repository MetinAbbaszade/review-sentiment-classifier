"""
Error analysis - find WHERE and WHY the models fail.

Input : results/evaluation/test_predictions_both.csv
Output: results/analysis/error_tags.csv        error rate of each model on reviews with a certain property
        results/analysis/error_candidates.csv  misclassified reviews to read, grouped by type

Two parts:
  1. Numbers: tag every review with simple properties (negation, "but", very short, ...)
     and compare each model's error rate on tagged reviews vs. all reviews.
     A much higher error rate on a tag = a SYSTEMATIC weakness, not bad luck.
  2. Reading: pick concrete misclassified reviews per group, so a human can write
     a hypothesis for each one (the task asks for at least 5).
"""

import re

import pandas as pd

from src.paths import RESULTS_ANALYSIS as RESULTS
from src.paths import TEST_PREDICTIONS_BOTH

SEED = 42
N_PER_GROUP = 6

# Simple text properties (heuristics - good enough to spot patterns, not perfect)
TAGS = {
    "negation": r"\b(?:not|no|never|nothing|none)\b|n['’]t\b",
    "contrast (but/however)": r"\b(?:but|however|although|though|except|yet)\b",
    "very short (<= 5 words)": None,      # computed from word count
    "long (> 100 words)": None,           # computed from word count
    "likely non-English": None,           # computed from common English words
}
ENGLISH_HINTS = {"the", "and", "is", "it", "i", "to", "a", "this", "was", "my", "for", "of", "not", "but"}


def tag_reviews(df: pd.DataFrame) -> pd.DataFrame:
    text = df["review"].fillna("").str.lower()
    words = text.str.findall(r"[a-záéíóúñü']+")
    n_words = words.str.len()
    tags = pd.DataFrame(index=df.index)
    for name, pattern in TAGS.items():
        if pattern:
            tags[name] = text.str.contains(pattern, regex=True)
    tags["very short (<= 5 words)"] = n_words <= 5
    tags["long (> 100 words)"] = n_words > 100
    tags["likely non-English"] = words.apply(lambda ws: len(ws) >= 4 and not (set(ws) & ENGLISH_HINTS))
    return tags


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TEST_PREDICTIONS_BOTH)
    df["baseline_wrong"] = df["baseline_pred"] != df["label"]
    df["transformer_wrong"] = df["transformer_pred"] != df["label"]
    # how confident the transformer was in its own answer
    df["transformer_conf"] = df.apply(lambda r: r[f"transformer_p_{r['transformer_pred']}"], axis=1).round(3)
    df["baseline_conf"] = df.apply(lambda r: r[f"baseline_p_{r['baseline_pred']}"], axis=1).round(3)

    # ─── 1. Error rate per text property ──────────────────────────────────
    tags = tag_reviews(df)
    rows = [{"tag": "ALL reviews", "n_reviews": len(df),
             "baseline_error_%": df["baseline_wrong"].mean() * 100,
             "transformer_error_%": df["transformer_wrong"].mean() * 100}]
    for tag in tags.columns:
        part = df[tags[tag]]
        rows.append({"tag": tag, "n_reviews": len(part),
                     "baseline_error_%": part["baseline_wrong"].mean() * 100 if len(part) else float("nan"),
                     "transformer_error_%": part["transformer_wrong"].mean() * 100 if len(part) else float("nan")})
    # error rate by TRUE class too (neutral is the known weak spot)
    for label in ["negative", "neutral", "positive"]:
        part = df[df["label"] == label]
        rows.append({"tag": f"true label = {label}", "n_reviews": len(part),
                     "baseline_error_%": part["baseline_wrong"].mean() * 100,
                     "transformer_error_%": part["transformer_wrong"].mean() * 100})
    tag_table = pd.DataFrame(rows).round(1)
    tag_table.to_csv(RESULTS / "error_tags.csv", index=False)
    print("=== Error rate (%) by review property - TEST set ===")
    print(tag_table.to_string(index=False))

    # ─── 2. Misclassified reviews to read, by group ───────────────────────
    groups = {
        "A. both wrong, transformer very confident": df[df["baseline_wrong"] & df["transformer_wrong"]]
            .sort_values("transformer_conf", ascending=False).head(N_PER_GROUP),
        "B. only transformer right": df[df["baseline_wrong"] & ~df["transformer_wrong"]]
            .sample(n=min(N_PER_GROUP, (df["baseline_wrong"] & ~df["transformer_wrong"]).sum()), random_state=SEED),
        "C. only baseline right": df[~df["baseline_wrong"] & df["transformer_wrong"]]
            .sample(n=min(N_PER_GROUP, (~df["baseline_wrong"] & df["transformer_wrong"]).sum()), random_state=SEED),
        "D. transformer: true neutral -> predicted negative": df[(df["label"] == "neutral") & (df["transformer_pred"] == "negative")]
            .sample(n=min(N_PER_GROUP, ((df["label"] == "neutral") & (df["transformer_pred"] == "negative")).sum()), random_state=SEED),
    }

    out = []
    for group, part in groups.items():
        print(f"\n\n=== {group} ===")
        for _, r in part.iterrows():
            print(f"\n[{r['id']}] {r['rating']:.0f}★ true={r['label']} | baseline={r['baseline_pred']} ({r['baseline_conf']:.2f})"
                  f" | transformer={r['transformer_pred']} ({r['transformer_conf']:.2f}, {r['transformer_stars']}★)")
            print("   " + re.sub(r"\s+", " ", str(r["review"]))[:400])
            out.append({"group": group, **r[["id", "rating", "label", "baseline_pred", "baseline_conf",
                                             "transformer_pred", "transformer_conf", "transformer_stars", "review"]].to_dict(),
                        "hypothesis": ""})

    pd.DataFrame(out).to_csv(RESULTS / "error_candidates.csv", index=False)
    print(f"\n\nSaved: results/analysis/error_tags.csv, results/analysis/error_candidates.csv ({len(out)} reviews to read)")


if __name__ == "__main__":
    main()