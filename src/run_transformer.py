"""
Pretrained transformer - NO fine-tuning.

Model : nlptown/bert-base-multilingual-uncased-sentiment
        (BERT fine-tuned by NLP Town on product reviews in 6 languages; predicts 1-5 stars)
Input : validation + test splits (via data_utils.load_split), column text_transformer
Output: results/transformer_predictions_validation.csv
        results/transformer_predictions_test.csv
        results/transformer_mapping.csv            (validation scores of the two star->class mappings)
        results/transformer_info.json              (model, device, truncation, speed, size)

The model is used as-is: it never sees our training data. The train split is not needed.
Its 1-5 star output is mapped to 3 classes with the same rule as our labels.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_utils import LABEL_ORDER, load_split

MODEL_NAME = os.environ.get("MODEL_NAME", "nlptown/bert-base-multilingual-uncased-sentiment")
RESULTS = Path("results")
MAX_LENGTH = 512      # BERT's limit: longer reviews are truncated (cut off at the end)
BATCH_SIZE = 32

# Stars -> our 3 classes
STAR_TO_CLASS = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}


def pick_device() -> torch.device:
    """Apple GPU (MPS) on a Mac, NVIDIA GPU (CUDA) on Colab, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.inference_mode()   # no gradients needed: we only predict, never train
def predict_star_probs(texts: list[str], tokenizer, model, device) -> np.ndarray:
    """Return an array (n_reviews x 5) with the probability of 1..5 stars for every review."""
    all_probs = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        # padding=True: reviews have different lengths, but the GPU needs a perfect rectangle,
        #   so shorter reviews are filled with 0s ([PAD]) up to the longest review's length.
        # attention_mask (created automatically, same shape as input_ids):
        #   1 = real piece of text -> the model reads it
        #   0 = padding            -> the model ignores it completely
        #   Without the mask, the model would treat the padding 0s as real words,
        #   and the extra "words" could change its answer.
        #   Example:
        #     input_ids      [101, 2293, 2009, 102,   0,   0]
        #     attention_mask [  1,    1,    1,   1,   0,   0]   <- last two are padding
        enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH,
                        return_tensors="pt").to(device)
        logits = model(**enc).logits                     # raw scores, one per star
        probs = torch.softmax(logits, dim=-1)            # -> probabilities that sum to 1
        all_probs.append(probs.float().cpu().numpy())
    return np.vstack(all_probs)


def star_probs_to_classes(star_probs: np.ndarray) -> pd.DataFrame:
    """
    Turn 5 star probabilities into 3 class probabilities and two possible predictions:
      pred_argmax : take the most likely star, then map it      (1-2 neg, 3 neu, 4-5 pos)
      pred_summed : add up the star probabilities per class, take the largest class
    The two can disagree, e.g. stars [0.05, 0.30, 0.35, 0.25, 0.05]:
      argmax -> 3 stars -> neutral;  summed -> neg 0.35, neu 0.35, pos 0.30 -> tie/negative.
    """
    p_neg = star_probs[:, 0] + star_probs[:, 1]
    p_neu = star_probs[:, 2]
    p_pos = star_probs[:, 3] + star_probs[:, 4]
    class_probs = np.column_stack([p_neg, p_neu, p_pos])

    stars = star_probs.argmax(axis=1) + 1
    return pd.DataFrame({
        "pred_stars": stars,
        "pred_argmax": [STAR_TO_CLASS[s] for s in stars],
        "pred_summed": np.array(LABEL_ORDER)[class_probs.argmax(axis=1)],
        "p_negative": p_neg.round(4),
        "p_neutral": p_neu.round(4),
        "p_positive": p_pos.round(4),
    })


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    device = pick_device()
    print(f"Device: {device}")

    # ─── Load the pretrained model (downloaded once, then cached) ─────────
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()
    load_seconds = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = n_params * 4 / 1024 / 1024                 # float32 = 4 bytes per weight
    print(f"Model: {MODEL_NAME}")
    print(f"Labels: {model.config.id2label}")
    print(f"Parameters: {n_params / 1e6:.0f} M (~{size_mb:.0f} MB in float32) | loaded in {load_seconds:.1f} s")

    val = load_split("validation")
    test = load_split("test")
    print(f"Validation: {len(val):,} reviews | Test: {len(test):,} reviews")

    # ─── How many reviews are longer than 512 tokens (= truncated)? ───────
    n_tokens = [len(ids) for ids in tokenizer(test["text_transformer"].tolist(), truncation=False)["input_ids"]]
    truncated = int(sum(n > MAX_LENGTH for n in n_tokens))
    print(f"Test reviews longer than {MAX_LENGTH} tokens (truncated): {truncated} "
          f"({truncated / len(test) * 100:.1f}%) | median length {int(np.median(n_tokens))} tokens")

    # Warm-up: the first batch on a GPU is slow (setup), so don't let it distort the timing
    predict_star_probs(val["text_transformer"].head(BATCH_SIZE).tolist(), tokenizer, model, device)

    # ─── Validation: choose the star -> class mapping ──────────────────
    print("\n=== Validation ===")
    t0 = time.perf_counter()
    val_probs = predict_star_probs(val["text_transformer"].tolist(), tokenizer, model, device)
    ms_per_review_batch = (time.perf_counter() - t0) / len(val) * 1000


    val_out = pd.concat([val[["id", "label", "rating"]], star_probs_to_classes(val_probs)], axis=1)
    mapping_rows = []
    for method in ["pred_argmax", "pred_summed"]:
        f1s = f1_score(val_out["label"], val_out[method], labels=LABEL_ORDER, average=None)
        mapping_rows.append({
            "mapping": method.replace("pred_", ""),
            "macro_f1": round(f1_score(val_out["label"], val_out[method], average="macro"), 4),
            **{f"f1_{lab}": round(f, 4) for lab, f in zip(LABEL_ORDER, f1s)},
        })
        print(f"{method:<12} macro F1={mapping_rows[-1]['macro_f1']:.3f}  "
              f"(neg {f1s[0]:.3f} | neu {f1s[1]:.3f} | pos {f1s[2]:.3f})")

    mapping = pd.DataFrame(mapping_rows)
    mapping.to_csv(RESULTS / "transformer_mapping.csv", index=False)
    best_method = "pred_" + mapping.loc[mapping["macro_f1"].idxmax(), "mapping"]

    print(f"Chosen mapping: {best_method}")

    val_out["pred"] = val_out[best_method]
    print("\n=== Validation report (chosen mapping) ===")
    print(classification_report(val_out["label"], val_out["pred"], labels=LABEL_ORDER, digits=3, zero_division=0))
    exact_star = (val_out["pred_stars"] == val_out["rating"]).mean()
    print(f"Exact star match (1-5): {exact_star * 100:.1f}%")
    val_out.to_csv(RESULTS / "transformer_predictions_validation.csv", index=False)

    # ─── Test: predict and SAVE only - evaluated in Step 7 ─────────────
    test_probs = predict_star_probs(test["text_transformer"].tolist(), tokenizer, model, device)
    test_out = pd.concat([test[["id", "label", "rating"]], star_probs_to_classes(test_probs)], axis=1)
    test_out["pred"] = test_out[best_method]
    test_out.to_csv(RESULTS / "transformer_predictions_test.csv", index=False)
    print(f"\nTest predictions saved -> results/transformer_predictions_test.csv (evaluated in Step 7)")

    # ─── Speed for ONE review at a time (real-time use case) ───────────
    sample = val["text_transformer"].head(100).tolist()
    t0 = time.perf_counter()
    for text in sample:
        predict_star_probs([text], tokenizer, model, device)
    ms_per_review_single = (time.perf_counter() - t0) / len(sample) * 1000

    info = {
        "model": MODEL_NAME,
        "fine_tuned": False,
        "mapping": best_method.replace("pred_", ""),
        "device": str(device),
        "max_length": MAX_LENGTH,
        "test_truncated_reviews": truncated,
        "parameters_millions": round(n_params / 1e6, 1),
        "model_size_mb": round(size_mb, 1),
        "load_seconds": round(load_seconds, 2),
        "ms_per_review_batch": round(ms_per_review_batch, 3),
        "ms_per_review_single": round(ms_per_review_single, 3),
        "batch_size": BATCH_SIZE,
    }
    (RESULTS / "transformer_info.json").write_text(json.dumps(info, indent=2))

    print("\n=== Cost ===")
    print(f"Parameters:            {n_params / 1e6:.0f} M  (~{size_mb:.0f} MB)")
    print(f"Speed, batches of {BATCH_SIZE}:  {ms_per_review_batch:.2f} ms per review ({device})")
    print(f"Speed, one at a time:  {ms_per_review_single:.2f} ms per review ({device})")
    print("\nSaved: results/transformer_predictions_validation.csv, transformer_predictions_test.csv, "
          "transformer_mapping.csv, transformer_info.json")


if __name__ == "__main__":
    main()