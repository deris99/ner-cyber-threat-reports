"""Entity-level metrics on BIO sequences.

All project metrics come from seqeval in strict mode with the IOB2 scheme: a
prediction is correct only if class and span boundaries match the gold
exactly, so "Lazarus" for "Lazarus Group" is an error. This is the setup of
the AnnoCTR paper, which makes its reference numbers comparable.
"""

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from src.data.loader import TARGET_CLASSES


def compute_entity_metrics(
    predictions: list[list[str]],
    references: list[list[str]],
) -> dict:
    """Compute micro, macro and per-class precision, recall and F1.

    One sequence per document or chunk; `predictions[i]` and `references[i]`
    must have the same length.

    Returns:
        The flat keys "precision", "recall" and "f1" hold the micro average,
        without a suffix, because the Trainer expects these names with
        `metric_for_best_model="f1"`. Macro values end in "_macro".
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions and references differ in length: "
            f"{len(predictions)} vs {len(references)}."
        )

    # zero_division=0 avoids NaN for a class neither predicted nor in gold
    report = classification_report(
        references,
        predictions,
        mode="strict",
        scheme=IOB2,
        output_dict=True,
        zero_division=0,
    )

    micro = report["micro avg"]
    macro = report["macro avg"]

    # seqeval returns NumPy types, and json.dump rejects numpy.int64
    result: dict = {
        "precision": float(micro["precision"]),
        "recall": float(micro["recall"]),
        "f1": float(micro["f1-score"]),
        "precision_macro": float(macro["precision"]),
        "recall_macro": float(macro["recall"]),
        "f1_macro": float(macro["f1-score"]),
        "support": int(micro["support"]),
        "per_class": {},
    }

    # All four classes are always present, so every report has the same shape
    # for the multi-seed aggregation
    for class_name in TARGET_CLASSES:
        if class_name in report:
            class_metrics = report[class_name]
            result["per_class"][class_name] = {
                "precision": float(class_metrics["precision"]),
                "recall": float(class_metrics["recall"]),
                "f1": float(class_metrics["f1-score"]),
                "support": int(class_metrics["support"]),
            }
        else:
            result["per_class"][class_name] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support": 0,
            }

    return result


def predictions_to_bio_sequences(
    predictions_ids: list[list[int]],
    labels_ids: list[list[int]],
    id2label: dict[int, str],
) -> tuple[list[list[str]], list[list[str]]]:
    """Convert id sequences to BIO strings, dropping positions labeled -100.

    Shared by the chunk-level `compute_metrics` and the document-level
    evaluation, so the two cannot diverge. Both returned lists keep only the
    positions where `labels_ids` is not -100.
    """
    predictions_bio: list[list[str]] = []
    labels_bio: list[list[str]] = []

    for pred_seq, label_seq in zip(predictions_ids, labels_ids):
        kept_preds: list[str] = []
        kept_labels: list[str] = []
        for p, l in zip(pred_seq, label_seq):
            if l == -100:
                continue
            kept_preds.append(id2label[int(p)])
            kept_labels.append(id2label[int(l)])
        predictions_bio.append(kept_preds)
        labels_bio.append(kept_labels)

    return predictions_bio, labels_bio