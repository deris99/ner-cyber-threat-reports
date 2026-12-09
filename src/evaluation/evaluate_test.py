"""Final test-set evaluation of the checkpoints selected on the dev set.

Each run is evaluated once, with the checkpoint recorded in its
`best_checkpoint_path` and the same document-level pipeline (cross-chunk
logit aggregation) used everywhere else. The test set is frozen: no choice of
hyperparameters, checkpoints or thresholds is made on these numbers. The
model is reloaded with `from_pretrained`, which applies the tensor name
conversions that non-strict loading skips. Per run it writes
`outputs/predictions/<run>_test.json`, the word-level predictions that the
bootstrap, confusion matrix and error analysis read instead of reloading a
model, and `outputs/runs/<run>/metrics_test.json`, the metrics with their
provenance.

Usage:
    python -m src.evaluation.evaluate_test --all   # 5 RoBERTa + 5 SecureBERT
    python -m src.evaluation.evaluate_test --run outputs/runs/roberta_seed42
    python -m src.evaluation.evaluate_test \\
        --checkpoint outputs/runs/roberta_seed42/checkpoint-280 \\
        --model-name roberta-base --seed 42
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.data.loader import TARGET_CLASSES, load_split_with_target_labels
from src.data.preprocess import load_label_mappings
from src.evaluation.evaluate import evaluate_document_level
from src.training.train import _default_run_name, _safe_name
from src.utils.env_info import get_environment_info
from src.utils.paths import PREDICTIONS_DIR, PROCESSED_DIR, RUNS_DIR

# Seeds of the multi-seed experiment, the default run list of --all
DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1024)

# Run folder prefix and HF model name, which also names the preprocessed dataset
MODEL_GROUPS: tuple[dict, ...] = (
    {"prefix": "roberta_seed", "model_name": "roberta-base"},
    {"prefix": "securebert_seed", "model_name": "ehsanaghaei/SecureBERT"},
)

SPLIT = "test"


def _load_run_metrics(run_dir: Path) -> dict:
    """Load a run's dev `metrics.json`, failing clearly if it is missing."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"{metrics_path} not found: the run has no dev metrics that name "
            "the checkpoint to evaluate."
        )
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_checkpoint_on_test(
    checkpoint: Path,
    model_name: str,
    seed: int,
    run_name: str,
    processed_dir: Path,
    dev_selection: dict,
    batch_size: int = 8,
) -> dict:
    """Evaluate one checkpoint on the test set and save predictions and metrics.

    Args:
        processed_dir: folder of the model's preprocessed DatasetDict.
        dev_selection: how the checkpoint was chosen on the dev set (metric
            and value), copied from metrics.json for traceability.

    Returns:
        The test metrics payload, as written to disk.
    """
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found on disk: {checkpoint}")

    _, id2label = load_label_mappings()

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(str(checkpoint))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    chunk_dataset = load_from_disk(str(processed_dir / SPLIT))
    raw_documents = load_split_with_target_labels(SPLIT)

    print(
        f"  Document-level evaluation on {len(raw_documents)} documents "
        f"({len(chunk_dataset)} chunks)..."
    )
    metrics, predictions_bio, references_bio = evaluate_document_level(
        model,
        tokenizer,
        chunk_dataset,
        raw_documents,
        id2label,
        device=device,
        batch_size=batch_size,
    )

    # --- Raw predictions (same format as the dev set) ---------------------
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    predictions_path = PREDICTIONS_DIR / f"{run_name}_test.json"
    predictions_dump = [
        {
            "document_id": doc_id,
            "tokens": [t.text for t in raw_documents[doc_id].tokens],
            "gold": references_bio[doc_id],
            "predicted": predictions_bio[doc_id],
        }
        for doc_id in range(len(raw_documents))
    ]
    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(predictions_dump, f, indent=2)

    # --- Test metrics with full provenance --------------------------------
    payload = {
        "run": {
            "name": run_name,
            "model_name": model_name,
            "seed": seed,
            "evaluated_at": datetime.now().isoformat(),
            "split": SPLIT,
            "checkpoint": str(checkpoint),
            "processed_dir": str(processed_dir),
            "batch_size": batch_size,
        },
        "dev_selection": dev_selection,
        "test_metrics_document_level": metrics,
        "n_documents": len(raw_documents),
        "n_chunks": len(chunk_dataset),
        "predictions_path": str(predictions_path),
        "environment": get_environment_info(),
        "note": (
            "Final evaluation on the test set. The test set is frozen: no "
            "choice of model or hyperparameters has been or is to be made on "
            "these numbers. The evaluated checkpoint is the one selected on the "
            "dev set and recorded in 'dev_selection'. Reloading that checkpoint "
            "with from_pretrained gives the same numbers again, without "
            "retraining."
        ),
    }

    metrics_test_path = RUNS_DIR / run_name / "metrics_test.json"
    metrics_test_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_test_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"    predictions -> {predictions_path}")
    print(f"    metrics     -> {metrics_test_path}")
    print(
        f"    F1 micro {metrics['f1'] * 100:6.2f} | "
        f"F1 macro {metrics['f1_macro'] * 100:6.2f} | "
        + " ".join(
            f"{c} {metrics['per_class'][c]['f1'] * 100:5.2f}" for c in TARGET_CLASSES
        )
    )
    return payload


def evaluate_run(run_dir: Path, batch_size: int = 8) -> dict | None:
    """Evaluate a run on the test set with the checkpoint named in its metrics.json.

    Returns None, after printing the reason, when the run cannot be evaluated
    (missing metrics or checkpoint), so that --all goes on with the others.
    """
    print(f"\n=== {run_dir.name} ===")
    try:
        metrics = _load_run_metrics(run_dir)
    except FileNotFoundError as exc:
        print(f"  [SKIP] {exc}")
        return None

    model_name = metrics["run"]["model_name"]
    seed = metrics["run"]["seed"]
    run_name = metrics["run"]["name"]
    checkpoint = metrics.get("best_checkpoint_path")
    if not checkpoint:
        print("  [SKIP] best_checkpoint_path missing from metrics.json.")
        return None

    processed_dir = PROCESSED_DIR / _safe_name(model_name)
    dev_selection = {
        "metric_for_best_model": "f1",
        "best_metric_value_dev_chunk_level": metrics.get("best_metric_for_selection"),
        "best_checkpoint_path": checkpoint,
        "source_metrics_json": str(run_dir / "metrics.json"),
        "note": (
            "The checkpoint was chosen during training by maximizing the "
            "chunk-level entity-level F1 on the dev set (metric_for_best_model). "
            "The test evaluation here had no influence on this choice."
        ),
    }

    print(f"  model      : {model_name} (seed {seed})")
    print(f"  checkpoint : {checkpoint}")
    return evaluate_checkpoint_on_test(
        checkpoint=Path(checkpoint),
        model_name=model_name,
        seed=seed,
        run_name=run_name,
        processed_dir=processed_dir,
        dev_selection=dev_selection,
        batch_size=batch_size,
    )


def _print_final_summary(payloads: list[dict]) -> None:
    """Print a summary table of all evaluated runs."""
    if not payloads:
        return
    print("\n" + "=" * 78)
    print(" Test set evaluation summary")
    print("=" * 78)
    header = f" {'run':<22} {'F1 micro':>9} {'F1 macro':>9} " + " ".join(
        f"{c:>8}" for c in TARGET_CLASSES
    )
    print(header)
    print(" " + "-" * (len(header) - 1))
    for p in payloads:
        m = p["test_metrics_document_level"]
        row = (
            f" {p['run']['name']:<22} "
            f"{m['f1'] * 100:>9.2f} {m['f1_macro'] * 100:>9.2f} "
            + " ".join(f"{m['per_class'][c]['f1'] * 100:>8.2f}" for c in TARGET_CLASSES)
        )
        print(row)
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all standard runs (5 RoBERTa + 5 SecureBERT).",
    )
    group.add_argument(
        "--run",
        type=Path,
        help="Folder of a single run (the checkpoint is read from metrics.json).",
    )
    group.add_argument(
        "--checkpoint",
        type=Path,
        help="Single checkpoint given by hand (needs --model-name and --seed).",
    )
    parser.add_argument("--model-name", default=None, help="Only with --checkpoint.")
    parser.add_argument("--seed", type=int, default=None, help="Only with --checkpoint.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Only with --checkpoint: preprocessed dataset. Default: derived from the model.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Seeds to evaluate in --all mode.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    payloads: list[dict] = []

    if args.all:
        for group_spec in MODEL_GROUPS:
            for seed in args.seeds:
                run_dir = RUNS_DIR / f"{group_spec['prefix']}{seed}"
                payload = evaluate_run(run_dir, batch_size=args.batch_size)
                if payload is not None:
                    payloads.append(payload)

    elif args.run is not None:
        payload = evaluate_run(args.run, batch_size=args.batch_size)
        if payload is not None:
            payloads.append(payload)

    else:  # --checkpoint
        if not args.model_name or args.seed is None:
            parser.error("--checkpoint requires --model-name and --seed.")
        model_name = args.model_name
        seed = args.seed
        run_name = _default_run_name(model_name, seed)
        processed_dir = args.processed_dir or (PROCESSED_DIR / _safe_name(model_name))
        dev_selection = {
            "note": "Checkpoint given by hand: no dev selection recorded."
        }
        print(f"\n=== {run_name} (manual checkpoint) ===")
        payload = evaluate_checkpoint_on_test(
            checkpoint=args.checkpoint,
            model_name=model_name,
            seed=seed,
            run_name=run_name,
            processed_dir=processed_dir,
            dev_selection=dev_selection,
            batch_size=args.batch_size,
        )
        payloads.append(payload)

    _print_final_summary(payloads)


if __name__ == "__main__":
    main()