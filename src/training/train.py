"""Fine-tune a transformer for NER on CTI reports.

Trains with `Trainer` on the DatasetDict from `src/data/build_dataset.py`,
selecting the best checkpoint by chunk-level F1 on the dev set, then reloads
that checkpoint and evaluates it at document level, merging predictions
across chunks. An intrinsic sanity check (loss, macro-F1, collapsed classes)
follows, with Table 11 of the AnnoCTR paper recorded as a reference only,
since the paper reports test-set results.

Writes `metrics.json` (hyperparameters, environment, timings, epoch log,
metrics, sanity check) and the word-level `predictions_dev.json`.

Usage:
    python -m src.training.train --model-name roberta-base --seed 42
    python -m src.training.train --model-name ehsanaghaei/SecureBERT --seed 42
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from src.data.loader import load_split_with_target_labels
from src.data.preprocess import load_label_mappings
from src.evaluation.evaluate import evaluate_document_level
from src.evaluation.metrics import (
    compute_entity_metrics,
    predictions_to_bio_sequences,
)
from src.utils.env_info import get_environment_info, get_gpu_peak_memory_mb
from src.utils.paths import PROCESSED_DIR, RUNS_DIR
from src.utils.seeds import set_all_seeds

def _json_default(obj):
    """Convert the NumPy scalars and arrays found in seqeval and Trainer logs."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} not serializable")

# AnnoCTR paper, Table 11 (RoBERTa cyber-only, mean F1 over 5 runs). Recorded
# for reference only: the paper reports the test set (34 documents), training
# evaluates on dev (16 documents, one outlier)
PAPER_REFERENCE_F1_TEST_SET = {
    "MALWARE": 69.3,
    "GROUP": 48.7,
    "ORG": 85.8,
    "LOC": 83.9,
}

# Low thresholds: they catch degenerate runs, not weak models
SANITY_MIN_F1_MACRO = 0.40
SANITY_MIN_F1_PER_CLASS = 0.20


def _safe_name(model_name: str) -> str:
    """Same folder naming as `build_dataset.py`."""
    return model_name.replace("/", "__")


def _default_run_name(model_name: str, seed: int) -> str:
    """Build the run name, e.g. roberta_seed42 or securebert_seed42."""
    base = model_name.split("/")[-1].lower().replace("-base", "")
    return f"{base}_seed{seed}"


def make_compute_metrics(id2label: dict[int, str]):
    """Build the chunk-level `compute_metrics` used to select the best checkpoint.

    Words in overlapping chunks are counted more than once, which is good
    enough to rank checkpoints; the reported metrics are document-level.
    """

    def compute_metrics(eval_pred):
        predictions_raw, labels = eval_pred
        predictions_ids = np.argmax(predictions_raw, axis=-1)

        predictions_bio, labels_bio = predictions_to_bio_sequences(
            predictions_ids.tolist(),
            labels.tolist(),
            id2label,
        )
        return compute_entity_metrics(predictions_bio, labels_bio)

    return compute_metrics


def run_intrinsic_sanity_check(
    metrics_doc_level: dict,
    epoch_log: list,
) -> dict:
    """Check that training did not fail, with no external reference.

    Criteria: training loss falls in at least half the steps; eval loss
    reaches its minimum in the last third of the epochs; macro-F1 above
    `SANITY_MIN_F1_MACRO`; no class below `SANITY_MIN_F1_PER_CLASS`. The
    eval-loss criterion is recorded but does not count towards `passed`.
    """
    per_class = metrics_doc_level["per_class"]

    # The Trainer log mixes training entries ('loss') and eval entries
    # ('eval_loss')
    train_losses = [e["loss"] for e in epoch_log if "loss" in e and "eval_loss" not in e]
    eval_losses = [e["eval_loss"] for e in epoch_log if "eval_loss" in e]

    # Criterion 1: training loss decreases in at least half the steps
    train_decreasing_ok = False
    if len(train_losses) >= 2:
        drops = sum(
            1 for i in range(1, len(train_losses)) if train_losses[i] < train_losses[i - 1]
        )
        train_decreasing_ok = drops >= (len(train_losses) - 1) // 2

    # Criterion 2: eval loss minimum in the last third of the epochs (or the
    # last 2 points with few epochs); an early minimum means later overfitting
    eval_min_position_ok = False
    if len(eval_losses) >= 3:
        min_idx = eval_losses.index(min(eval_losses))
        cutoff = max(len(eval_losses) - 2, len(eval_losses) * 2 // 3)
        eval_min_position_ok = min_idx >= cutoff

    # Criteria 3 and 4: entity-level metrics
    f1_macro = metrics_doc_level["f1_macro"]
    f1_macro_ok = f1_macro >= SANITY_MIN_F1_MACRO
    class_f1s = {c: per_class[c]["f1"] for c in per_class}
    per_class_ok = {c: f1 >= SANITY_MIN_F1_PER_CLASS for c, f1 in class_f1s.items()}
    no_class_collapsed = all(per_class_ok.values())

    # Reference only, not a criterion
    deltas_vs_paper: dict[str, float] = {}
    for class_name, ref_f1 in PAPER_REFERENCE_F1_TEST_SET.items():
        run_f1 = per_class[class_name]["f1"] * 100.0
        deltas_vs_paper[class_name] = round(run_f1 - ref_f1, 2)

    return {
        "criteria": {
            "training_loss_decreasing": train_decreasing_ok,
            "eval_loss_minimum_late": eval_min_position_ok,
            "f1_macro_above_threshold": f1_macro_ok,
            "no_class_collapsed": no_class_collapsed,
            "per_class_above_threshold": per_class_ok,
        },
        "thresholds": {
            "f1_macro_min": SANITY_MIN_F1_MACRO,
            "f1_per_class_min": SANITY_MIN_F1_PER_CLASS,
        },
        "observed": {
            "f1_macro": round(f1_macro, 4),
            "f1_per_class": {c: round(f1, 4) for c, f1 in class_f1s.items()},
            "train_loss_curve": [round(l, 4) for l in train_losses],
            "eval_loss_curve": [round(l, 4) for l in eval_losses],
        },
        "reference_paper_test_set_f1": PAPER_REFERENCE_F1_TEST_SET,
        "deltas_vs_paper_test_set_note": (
            "Informative comparison with Table 11 of the AnnoCTR paper (RoBERTa "
            "cyber-only). The paper's numbers are on the test set, ours on the "
            "dev set: the difference is structural, not a failure of the "
            "pipeline. The rigorous comparison will be made on the test set at the end of the project."
        ),
        "deltas_vs_paper_test_set": deltas_vs_paper,
        "passed": (
            train_decreasing_ok
            and f1_macro_ok
            and no_class_collapsed
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        required=True,
        help="Hugging Face model name "
        "(e.g. roberta-base, ehsanaghaei/SecureBERT).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=8,
        help="Default 8 epochs, chosen on dev by comparing 4, 6 and 8 epochs "
        "with RoBERTa-base, seed 42 (Section 8.2 of the report).",
    )

    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size per device. With 512-subtoken chunks, values "
        "above 8 risk running out of memory on the RTX 4060 8GB.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=2,
        help="Micro-batches to accumulate before each step. "
        "Effective batch = batch_size * gradient_accumulation_steps.",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run folder name. Default: built from model and seed.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Preprocessed dataset folder. Default: "
        "outputs/processed/<safe_model_name>.",
    )
    args = parser.parse_args()

    run_name = args.run_name or _default_run_name(args.model_name, args.seed)
    processed_dir = args.processed_dir or (PROCESSED_DIR / _safe_name(args.model_name))
    output_dir = RUNS_DIR / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now()
    start_time = time.time()

    print(f"=== Run: {run_name} ===")
    print(f"  model         : {args.model_name}")
    print(f"  seed          : {args.seed}")
    print(f"  dataset       : {processed_dir}")
    print(f"  output_dir    : {output_dir}")
    print(f"  lr            : {args.learning_rate}")
    print(
        f"  batch_size    : {args.batch_size} "
        f"(grad_accum={args.gradient_accumulation_steps}, "
        f"effective={args.batch_size * args.gradient_accumulation_steps})"
    )
    print(f"  num_epochs    : {args.num_epochs}")
    print(f"  weight_decay  : {args.weight_decay}")
    print()

    set_all_seeds(args.seed)

    label2id, id2label = load_label_mappings()
    num_labels = len(label2id)

    dataset = load_from_disk(str(processed_dir))
    train_dataset = dataset["train"]
    dev_dataset = dataset["dev"]

    # document_id and chunk_word_ids serve only the document-level evaluation,
    # and the data collator cannot pad chunk_word_ids; dev_dataset keeps them
    train_for_trainer = train_dataset.remove_columns(["document_id", "chunk_word_ids"])
    dev_for_trainer = dev_dataset.remove_columns(["document_id", "chunk_word_ids"])

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        label_pad_token_id=-100,
    )

    # The best checkpoint is picked by chunk-level F1; see the reload before
    # the final evaluation. Checkpoints take about 500 MB each.
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=args.seed,
        logging_strategy="epoch",
        report_to="none",
        remove_unused_columns=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_for_trainer,
        eval_dataset=dev_for_trainer,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(id2label),
    )

    # The peak must refer to this run only
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("Training...")
    train_start = time.time()
    trainer.train()
    duration_train = time.time() - train_start
    print(
        f"\nTraining finished in {duration_train:.1f}s "
        f"({duration_train / 60:.1f} min)"
    )

    vram_peak_mb = get_gpu_peak_memory_mb()
    if vram_peak_mb is not None:
        print(f"VRAM peak: {vram_peak_mb:.1f} MB")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load_best_model_at_end restores the best checkpoint non-strictly and skips
    # the LayerNorm name conversion, so those tensors keep their last-step
    # values (report, Appendix A.2); from_pretrained applies the conversion
    best_checkpoint_path = trainer.state.best_model_checkpoint
    if best_checkpoint_path:
        model_for_eval = AutoModelForTokenClassification.from_pretrained(
            best_checkpoint_path
        )
        eval_model_source = best_checkpoint_path
    else:
        # No checkpoint on disk (only with save_strategy="no"): evaluate the
        # in-memory model
        model_for_eval = trainer.model
        eval_model_source = "in_memory_final_model"
    model_for_eval.to(device)

    raw_dev_documents = load_split_with_target_labels("dev")

    print("\nDocument-level evaluation on the dev set "
          "(with cross-chunk aggregation)...")
    dev_metrics_doc_level, dev_predictions, dev_references = evaluate_document_level(
        model_for_eval,
        tokenizer,
        dev_dataset,
        raw_dev_documents,
        id2label,
        device=device,
        batch_size=args.batch_size,
    )

    sanity = run_intrinsic_sanity_check(
        dev_metrics_doc_level,
        epoch_log=list(trainer.state.log_history),
    )

    print("\n=== Intrinsic sanity check (dev set) ===")
    for name, ok in sanity["criteria"].items():
        if isinstance(ok, dict):
            # per_class_above_threshold is nested
            all_ok = all(ok.values())
            flag = "OK  " if all_ok else "FAIL"
            print(f"  [{flag}] {name}: {ok}")
        else:
            flag = "OK  " if ok else "FAIL"
            print(f"  [{flag}] {name}")

    print(
        f"\n  F1 macro (dev): {sanity['observed']['f1_macro']:.4f}  "
        f"(threshold {SANITY_MIN_F1_MACRO})"
    )
    print("\n  Informative comparison with Table 11 of the AnnoCTR paper (test set):")
    for class_name, ref in PAPER_REFERENCE_F1_TEST_SET.items():
        run_f1 = dev_metrics_doc_level["per_class"][class_name]["f1"] * 100.0
        delta = sanity["deltas_vs_paper_test_set"][class_name]
        print(
            f"    {class_name:8s}: dev(run)={run_f1:5.2f}  test(paper)={ref:5.2f}  "
            f"delta={delta:+.2f}"
        )
    print(
        "\n  Note: the paper's numbers are on the test set (34 docs), ours on the\n"
        "  dev set (16 docs, with an outlier documented in the EDA). The\n"
        "  rigorous comparison will be made at the end of the project, when\n"
        "  evaluating on the test set is allowed.\n"
        f"\n  Sanity check outcome: {'PASS' if sanity['passed'] else 'FAIL (investigate)'}"
    )

    # Same schema for every run, so the aggregation reads the same fields
    finished_at = datetime.now()
    duration_total = time.time() - start_time

    # Full Trainer log, unfiltered: it also holds learning rate and runtime
    # per epoch
    epoch_log = list(trainer.state.log_history)

    metrics_payload = {
        "run": {
            "name": run_name,
            "model_name": args.model_name,
            "seed": args.seed,
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "duration_seconds_total": round(duration_total, 1),
            "duration_seconds_training": round(duration_train, 1),
            "output_dir": str(output_dir),
        },
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "batch_size_per_device": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "num_epochs": args.num_epochs,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            # Set in build_dataset.py, repeated so metrics.json describes the
            # whole run
            "max_length": 512,
            "stride": 128,
        },
        "environment": {
            **get_environment_info(),
            "vram_peak_mb": vram_peak_mb,
        },
        "epoch_log": epoch_log,
        "best_metric_for_selection": trainer.state.best_metric,
        "best_checkpoint_path": trainer.state.best_model_checkpoint,
        # Checkpoint on disk or in-memory model
        "eval_model_source": eval_model_source,
        "dev_metrics_document_level": dev_metrics_doc_level,
        "sanity_check": sanity,
    }

    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_payload, f, indent=2, default=_json_default)
    print(f"\nMetrics saved to {metrics_path}")

    # Saved so error analysis never needs another forward pass
    predictions_path = output_dir / "predictions_dev.json"
    predictions_dump = [
        {
            "document_id": doc_id,
            "tokens": [t.text for t in raw_dev_documents[doc_id].tokens],
            "gold": dev_references[doc_id],
            "predicted": dev_predictions[doc_id],
        }
        for doc_id in range(len(raw_dev_documents))
    ]
    with open(predictions_path, "w") as f:
        json.dump(predictions_dump, f, indent=2)
    print(f"Dev predictions saved to {predictions_path}")

    if not sanity["passed"]:
        print(
            "\n[WARNING] Intrinsic sanity check not passed. "
            "Possible causes: the loss does not decrease (LR too high or corrupted data); "
            "a class collapsed to zero (wrong label mapping); "
            "macro-F1 below threshold (the model did not learn). "
            "Rerun the preprocessing tests before going on: "
            "python -m src.data.check_alignment --model <model> "
            "and python -m src.evaluation.check_aggregate."
        )


if __name__ == "__main__":
    main()