"""Project path constants.

All paths derive from PROJECT_ROOT, computed from the location of this file,
so they do not depend on the working directory (root, notebooks/, src/).
"""

from pathlib import Path

# paths.py -> utils -> src -> root
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SRC_DIR: Path = PROJECT_ROOT / "src"
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

ANNOCTR_DIR: Path = DATA_DIR / "anno-ctr-lrec-coling-2024" / "AnnoCTR"
NER_BIO_DIR: Path = ANNOCTR_DIR / "ner_bio"

TRAIN_BIO: Path = NER_BIO_DIR / "train.bio"
DEV_BIO: Path = NER_BIO_DIR / "dev.bio"
TEST_BIO: Path = NER_BIO_DIR / "test.bio"

LABELS_JSON: Path = CONFIGS_DIR / "labels.json"

# Tokenized Hugging Face datasets, built once by build_dataset.py
PROCESSED_DIR: Path = OUTPUTS_DIR / "processed"

# One subfolder per training run: checkpoints, metrics.json, predictions
RUNS_DIR: Path = OUTPUTS_DIR / "runs"

# Multi-seed aggregates, one JSON per group of runs
AGGREGATED_DIR: Path = OUTPUTS_DIR / "aggregated"

# Versioned, unlike the rest of data/: the upstream source changes over time
# and the baseline must stay reproducible on the same dictionaries
GAZETTEERS_DIR: Path = DATA_DIR / "gazetteers"

BASELINE_DIR: Path = OUTPUTS_DIR / "baseline"

# Word-level test predictions, saved once at final evaluation. Bootstrap,
# confusion matrix and error analysis read them instead of reloading a model.
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"


def as_project_relative(path) -> str:
    """Return a path relative to PROJECT_ROOT, for paths written to artifacts.

    A path outside the root is returned unchanged, since rewriting it as
    relative would point to the wrong file. Checkpoint paths recorded by
    another copy of the project go through `checkpoint_label` instead.
    """
    p = Path(path)
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)




def checkpoint_label(path) -> str:
    """Identify a checkpoint as `<run>/<checkpoint-N>`, without the directory.

    The `best_checkpoint_path` values in `metrics.json` are absolute paths on
    the training machine, and the checkpoints are not distributed: the name
    is enough to tell which one was selected. Idempotent on short labels.
    """
    parts = Path(path).parts
    return "/".join(parts[-2:]) if len(parts) >= 2 else str(path)