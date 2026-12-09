"""Document-level evaluation with cross-chunk aggregation of the predictions.

During training the Trainer scores padded chunks, so a word in overlapping
chunks counts more than once: enough to select a checkpoint, but not the
metric of the AnnoCTR paper. Here the model predicts logits on every chunk,
the logits are averaged per word (`aggregate.py`), and the document-level
BIO sequences go to seqeval in strict mode. `evaluate_document_level` runs
this at the end of training; the CLI re-evaluates a saved checkpoint.

Usage:
    python -m src.evaluation.evaluate --checkpoint <dir> \\
        --processed-dir outputs/processed/roberta-base
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, load_from_disk
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.data.loader import Document, load_split_with_target_labels
from src.data.preprocess import load_label_mappings
from src.evaluation.aggregate import aggregate_chunk_predictions
from src.evaluation.metrics import compute_entity_metrics


def _pad_to_max(
    sequences: list[list[int]],
    pad_value: int,
) -> list[list[int]]:
    """Pad sequences to the longest one; inference needs no label handling."""
    max_len = max(len(s) for s in sequences)
    return [s + [pad_value] * (max_len - len(s)) for s in sequences]


@torch.no_grad()
def predict_logits_for_chunks(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    chunk_dataset: Dataset,
    device: str,
    batch_size: int = 8,
) -> dict[int, list[tuple[np.ndarray, list[int]]]]:
    """Run the model on all chunks and group the logits by source document.

    Returns:
        {document_id: [(logits, word_ids), ...]}, with logits of shape
        (chunk length, num_labels) already cut to the unpadded length.
    """
    model.eval()
    logits_by_doc: dict[int, list[tuple[np.ndarray, list[int]]]] = {}

    n_chunks = len(chunk_dataset)
    pad_id = tokenizer.pad_token_id

    for start in range(0, n_chunks, batch_size):
        end = min(start + batch_size, n_chunks)
        batch = chunk_dataset[start:end]

        input_ids_raw: list[list[int]] = batch["input_ids"]
        attention_raw: list[list[int]] = batch["attention_mask"]
        document_ids: list[int] = batch["document_id"]
        word_ids_per_chunk: list[list[int]] = batch["chunk_word_ids"]

        # Lengths before padding, to cut the logits back
        chunk_lens = [len(x) for x in input_ids_raw]

        input_ids_tensor = torch.tensor(
            _pad_to_max(input_ids_raw, pad_id), dtype=torch.long, device=device
        )
        attention_tensor = torch.tensor(
            _pad_to_max(attention_raw, 0), dtype=torch.long, device=device
        )

        outputs = model(input_ids=input_ids_tensor, attention_mask=attention_tensor)
        logits = outputs.logits.cpu().numpy()  # (B, max_len, num_labels)

        for i, doc_id in enumerate(document_ids):
            chunk_len = chunk_lens[i]
            chunk_logits = logits[i, :chunk_len]  # Drop the padding
            chunk_word_ids = word_ids_per_chunk[i]
            logits_by_doc.setdefault(doc_id, []).append(
                (chunk_logits, chunk_word_ids)
            )

    return logits_by_doc


def aggregate_to_word_predictions(
    logits_by_doc: dict[int, list[tuple[np.ndarray, list[int]]]],
    raw_documents: list[Document],
    id2label: dict[int, str],
) -> tuple[list[list[str]], list[list[str]]]:
    """Aggregate each document's chunks into BIO predictions, with the gold labels."""
    predictions_bio: list[list[str]] = []
    references_bio: list[list[str]] = []

    for doc_id, doc in enumerate(raw_documents):
        if doc_id not in logits_by_doc:
            # Every document has at least one chunk unless preprocessing broke
            raise RuntimeError(
                f"Document {doc_id} has no chunks: the pipeline is broken."
            )
        chunks = logits_by_doc[doc_id]
        logits_per_chunk = [c[0] for c in chunks]
        word_ids_per_chunk = [c[1] for c in chunks]
        num_words = len(doc.tokens)

        predictions, _, _ = aggregate_chunk_predictions(
            logits_per_chunk, word_ids_per_chunk, num_words
        )
        pred_bio = [id2label[int(p)] for p in predictions]
        gold_bio = [t.target_label for t in doc.tokens]

        predictions_bio.append(pred_bio)
        references_bio.append(gold_bio)

    return predictions_bio, references_bio


def evaluate_document_level(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    chunk_dataset: Dataset,
    raw_documents: list[Document],
    id2label: dict[int, str],
    device: str,
    batch_size: int = 8,
) -> tuple[dict, list[list[str]], list[list[str]]]:
    """Evaluate a model on one split at document level.

    Args:
        model: model already on `device`.
        tokenizer: used only for `pad_token_id`.
        chunk_dataset: chunks with input_ids, attention_mask, document_id and
            chunk_word_ids.
        raw_documents: the split's documents, for word counts and gold labels.

    Returns:
        (metrics, predictions_bio, references_bio); the sequences are returned
        so callers can save them for the error analysis.
    """
    logits_by_doc = predict_logits_for_chunks(
        model, tokenizer, chunk_dataset, device=device, batch_size=batch_size
    )
    predictions_bio, references_bio = aggregate_to_word_predictions(
        logits_by_doc, raw_documents, id2label
    )
    metrics = compute_entity_metrics(predictions_bio, references_bio)
    return metrics, predictions_bio, references_bio


def main() -> None:
    """Evaluate a saved checkpoint on one split (default: dev)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Folder of the checkpoint to evaluate.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        required=True,
        help="Preprocessed dataset folder "
        "(e.g. outputs/processed/roberta-base).",
    )
    parser.add_argument(
        "--split",
        default="dev",
        choices=["train", "dev", "test"],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="If given, save the metrics to this JSON file.",
    )
    args = parser.parse_args()

    _, id2label = load_label_mappings()

    print(f"Loading the model from {args.checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(args.checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    chunk_dataset = load_from_disk(str(args.processed_dir / args.split))
    raw_documents = load_split_with_target_labels(args.split)

    print(f"Document-level evaluation on split={args.split} "
          f"({len(raw_documents)} documents, {len(chunk_dataset)} chunks)")
    metrics, _, _ = evaluate_document_level(
        model,
        tokenizer,
        chunk_dataset,
        raw_documents,
        id2label,
        device=device,
        batch_size=args.batch_size,
    )

    print(f"\n=== Strict entity-level metrics ({args.split}) ===")
    print(f"  Precision (micro): {metrics['precision']:.4f}")
    print(f"  Recall    (micro): {metrics['recall']:.4f}")
    print(f"  F1        (micro): {metrics['f1']:.4f}")
    print(f"  F1        (macro): {metrics['f1_macro']:.4f}")
    print("\n  Per class:")
    for class_name, class_metrics in metrics["per_class"].items():
        print(
            f"    {class_name:8s} P={class_metrics['precision']:.4f} "
            f"R={class_metrics['recall']:.4f} F1={class_metrics['f1']:.4f} "
            f"(support={class_metrics['support']})"
        )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to {args.output_json}")


if __name__ == "__main__":
    main()