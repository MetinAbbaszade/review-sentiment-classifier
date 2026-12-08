"""
Every file and folder the pipeline reads or writes, in one place.

Paths are anchored at the repository root, so scripts work from any working directory.
Run scripts as modules from the repo root, e.g.  python -m src.models.baseline
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ─── Data ─────────────────────────────────────────────────────────────
RAW_FILE = ROOT / "data/raw/All_Beauty.jsonl"
REVIEWS_FILE = ROOT / "data/processed/reviews.csv"
CLEAN_FILE = ROOT / "data/processed/reviews_clean.csv"
SPLIT_FILE = ROOT / "data/processed/split.csv"

# ─── Trained models (git-ignored) ─────────────────────────────────────
MODEL_FILE = ROOT / "models/baseline.joblib"

# ─── Results, one folder per stage ────────────────────────────────────
RESULTS = ROOT / "results"
RESULTS_DATA = RESULTS / "data"                 # exploration + split summary
RESULTS_BASELINE = RESULTS / "baseline"         # TF-IDF + LogReg
RESULTS_TRANSFORMER = RESULTS / "transformer"   # pretrained transformer
RESULTS_EVAL = RESULTS / "evaluation"           # both models on the test set
RESULTS_ANALYSIS = RESULTS / "analysis"         # class imbalance + error analysis

# Files read by more than one stage
BASELINE_INFO = RESULTS_BASELINE / "info.json"
TRANSFORMER_INFO = RESULTS_TRANSFORMER / "info.json"
TRANSFORMER_PRED_TEST = RESULTS_TRANSFORMER / "predictions_test.csv"
TEST_PREDICTIONS_BOTH = RESULTS_EVAL / "test_predictions_both.csv"


def rel(path: Path) -> str:
    """Path relative to the repo root, for readable log messages."""
    return str(path.relative_to(ROOT))
