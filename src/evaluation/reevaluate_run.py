"""Re-evaluate a finished run from the checkpoint saved on disk.

By default the script is a diagnostic: it reruns the document-level
evaluation with the checkpoint named in `metrics.json` and compares the
result with the recorded metrics. If they match, the model evaluated during
the run was that checkpoint; if not, the recorded metrics cannot be traced
to an identifiable artifact. With `--write` it replaces the recorded metrics
with the recomputed ones, keeping the superseded values in a `reevaluation`
block and a copy of the original files. The model is loaded with
`from_pretrained`, which applies the naming conversions that non-strict
loading skips. The batch size must match training: the same chunks in the
same batches keep the floating-point sums in the same order, so the
comparison is exact.

Usage:
    python -m src.evaluation.reevaluate_run --run outputs/runs/roberta_seed42
    python -m src.evaluation.reevaluate_run --run outputs/runs/roberta_seed1024 \\
        --write --reason "description of the reason"
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.data.loader import TARGET_CLASSES, load_split_with_target_labels
from src.data.preprocess import load_label_mappings
from src.evaluation.evaluate import evaluate_document_level

# Imported from training, not rewritten, so the recomputed sanity check is the
# run's own and cannot drift from it
from src.training.train import _safe_name, run_intrinsic_sanity_check
from src.utils.paths import PROCESSED_DIR


# Not zero: GPU inference can differ in the last significant digit between
# executions, while a real difference between two models is orders of
# magnitude larger
IDENTICAL_TOLERANCE = 1e-6


def _metric_rows(old: dict, new: dict) -> list[tuple[str, float, float]]:
    """Return (label, recorded, recomputed) triples, global metrics first."""
    rows: list[tuple[str, float, float]] = [
        ("F1 micro", old["f1"], new["f1"]),
        ("F1 macro", old["f1_macro"], new["f1_macro"]),
        ("Precision micro", old["precision"], new["precision"]),
        ("Recall micro", old["recall"], new["recall"]),
    ]
    for class_name in TARGET_CLASSES:
        rows.append(
            (
                f"F1 {class_name}",
                old["per_class"][class_name]["f1"],
                new["per_class"][class_name]["f1"],
            )
        )
    return rows


def compare_metrics(old: dict, new: dict) -> float:
    """Print recorded against recomputed metrics; return the largest absolute delta in points."""
    rows = _metric_rows(old, new)

    print(f"\n  {'Metric':<18} {'recorded':>11} {'recomputed':>12} {'delta':>9}")
    print("  " + "-" * 53)
    max_abs_delta = 0.0
    for label, old_value, new_value in rows:
        delta = (new_value - old_value) * 100.0
        max_abs_delta = max(max_abs_delta, abs(delta))
        print(
            f"  {label:<18} {old_value * 100:>10.4f} {new_value * 100:>11.4f} "
            f"{delta:>+9.4f}"
        )

    return max_abs_delta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Folder of the run to re-evaluate.",
    )
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Preprocessed dataset folder. Default: derived from the model "
        "name recorded in metrics.json.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Must match the one used in training for the comparison with "
        "the recorded metrics to be exact.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Replace the recorded metrics with the recomputed ones. "
        "Without this flag the script is read-only.",
    )
    parser.add_argument(
        "--reason",
        default=None,
        help="Reason for the correction, saved in the file. Required with --write.",
    )
    args = parser.parse_args()

    if args.write and not args.reason:
        parser.error("--write requires --reason: a correction without a written "
                     "reason cannot be reconstructed.")
    if args.write and args.split != "dev":
        parser.error("Rewriting is supported only for the dev split, "
                     "the only split recorded in metrics.json.")

    metrics_path = args.run / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"{metrics_path} not found.")

    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    model_name = metrics["run"]["model_name"]
    seed = metrics["run"]["seed"]
    checkpoint = metrics.get("best_checkpoint_path")
    if not checkpoint:
        raise RuntimeError("best_checkpoint_path missing from metrics.json.")

    checkpoint_dir = Path(checkpoint)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found on disk: {checkpoint_dir}")

    processed_dir = args.processed_dir or (PROCESSED_DIR / _safe_name(model_name))

    print(f"=== Re-evaluation of {args.run.name} ===")
    print(f"  model      : {model_name} (seed {seed})")
    print(f"  checkpoint : {checkpoint_dir}")
    print(f"  split      : {args.split}")
    print(f"  dataset    : {processed_dir}")
    print(f"  mode       : {'WRITE' if args.write else 'read-only'}")

    _, id2label = load_label_mappings()

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(str(checkpoint_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    chunk_dataset = load_from_disk(str(processed_dir / args.split))
    raw_documents = load_split_with_target_labels(args.split)

    print(f"\n  Document-level evaluation on {len(raw_documents)} documents "
          f"({len(chunk_dataset)} chunks)...")
    new_metrics, predictions, references = evaluate_document_level(
        model,
        tokenizer,
        chunk_dataset,
        raw_documents,
        id2label,
        device=device,
        batch_size=args.batch_size,
    )

    if args.split != "dev":
        # Only dev metrics are recorded, so there is nothing to compare with
        print(f"\n  F1 micro: {new_metrics['f1'] * 100:.4f}")
        print(f"  F1 macro: {new_metrics['f1_macro'] * 100:.4f}")
        return

    old_metrics = metrics["dev_metrics_document_level"]
    max_abs_delta = compare_metrics(old_metrics, new_metrics)

    print()
    if max_abs_delta < IDENTICAL_TOLERANCE:
        print(
            f"  VERDICT: identical metrics (max delta {max_abs_delta:.2e} "
            "points). The model evaluated during the run was the declared "
            "checkpoint."
        )
    else:
        print(
            f"  VERDICT: DIFFERENT metrics (max delta {max_abs_delta:.4f} "
            "points). The model evaluated during the run did not match the "
            "declared checkpoint."
        )

    if not args.write:
        print("\n  No file modified (read-only mode).")
        return

    # --- Rewrite ----------------------------------------------------------
    # The original files are backed up first. An existing backup comes from an
    # earlier re-evaluation and holds the original values, so it is kept
    backups: list[str] = []
    for filename in ("metrics.json", "predictions_dev.json"):
        source = args.run / filename
        if not source.exists():
            continue
        backup = args.run / f"{Path(filename).stem}_before_reevaluation.json"
        if backup.exists():
            print(f"\n  [note] {backup.name} already exists: not overwritten "
                  "(it keeps the original values).")
        else:
            shutil.copy2(source, backup)
            print(f"  Backup copy: {backup}")
        backups.append(str(backup))

    new_sanity = run_intrinsic_sanity_check(
        new_metrics, epoch_log=metrics.get("epoch_log", [])
    )

    metrics["reevaluation"] = {
        "performed_at": datetime.now().isoformat(),
        "script": "src.evaluation.reevaluate_run",
        "reason": args.reason,
        "checkpoint": str(checkpoint_dir),
        "split": args.split,
        "batch_size": args.batch_size,
        "max_abs_delta_points": round(max_abs_delta, 6),
        "backup_files": backups,
        "note": (
            "The document-level metrics in this file were recomputed by "
            "loading the checkpoint from disk with from_pretrained. The values "
            "they replace are kept in full below: no number produced by this "
            "run was lost."
        ),
        "superseded_dev_metrics_document_level": old_metrics,
        "superseded_sanity_check": metrics.get("sanity_check"),
    }
    metrics["dev_metrics_document_level"] = new_metrics
    metrics["sanity_check"] = new_sanity
    metrics["eval_model_source"] = str(checkpoint_dir)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics updated in {metrics_path}")

    predictions_path = args.run / "predictions_dev.json"
    predictions_dump = [
        {
            "document_id": doc_id,
            "tokens": [t.text for t in raw_documents[doc_id].tokens],
            "gold": references[doc_id],
            "predicted": predictions[doc_id],
        }
        for doc_id in range(len(raw_documents))
    ]
    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(predictions_dump, f, indent=2)
    print(f"  Predictions updated in {predictions_path}")

    print(
        f"\n  Recomputed sanity check: "
        f"{'PASS' if new_sanity['passed'] else 'FAIL'}"
    )


if __name__ == "__main__":
    main()