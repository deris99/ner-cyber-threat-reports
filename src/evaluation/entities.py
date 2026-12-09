"""Strict IOB2 entity extraction and entity-level metrics from plain lists.

The reported metrics come from seqeval (`metrics.py`), but the bootstrap and
the confusion matrix need the individual spans, and the bootstrap recomputes
F1 thousands of times on document subsets. This extractor reproduces
seqeval's strict IOB2 semantics: an entity starts only at `B-X` and continues
with `I-X`; an `I-X` that does not continue an open entity of type X yields
nothing. The callers check on the full test set that the F1 scores computed
here match seqeval's.

Spans are `(label, start, end)` with inclusive word indices, as in seqeval's
`get_entities`.
"""

from src.data.loader import TARGET_CLASSES


def extract_entities_strict(bio: list[str]) -> list[tuple[str, int, int]]:
    """Extract `(label, start, end)` spans with strict IOB2 semantics.

    An `I-X` that does not continue an open entity of type X is dropped
    without opening one: this rule separates strict from lenient mode.
    """
    entities: list[tuple[str, int, int]] = []
    current_label: str | None = None
    current_start: int = -1

    def _flush(end_idx: int) -> None:
        nonlocal current_label, current_start
        if current_label is not None:
            entities.append((current_label, current_start, end_idx))
        current_label = None
        current_start = -1

    for i, tag in enumerate(bio):
        # 'O', an empty string or any tag without B-/I- closes the open entity
        if "-" not in tag:
            _flush(i - 1)
            continue

        prefix, _, label = tag.partition("-")
        if prefix == "B":
            _flush(i - 1)
            current_label = label
            current_start = i
        elif prefix == "I":
            if current_label == label:
                continue  # Extends the open entity of the same type
            # Invalid I- (no open entity, or another type): close and open nothing
            _flush(i - 1)
        else:
            _flush(i - 1)

    _flush(len(bio) - 1)
    return entities


def entities_by_class(bio: list[str]) -> dict[str, set[tuple[int, int]]]:
    """Group the `(start, end)` entity spans of a BIO sequence by target class.

    Non-target classes do not occur in the project data and are ignored.
    """
    result: dict[str, set[tuple[int, int]]] = {c: set() for c in TARGET_CLASSES}
    for label, start, end in extract_entities_strict(bio):
        if label in result:
            result[label].add((start, end))
    return result


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Return precision, recall and F1 from counts; 0.0 on a zero denominator.

    Matches `zero_division=0` in seqeval.
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def per_document_class_counts(
    predictions_bio: list[list[str]],
    references_bio: list[list[str]],
) -> list[dict[str, tuple[int, int, int]]]:
    """Return the per-class `(tp, fp, fn)` counts of every document.

    Precomputed for the bootstrap: a resample becomes a sum of document
    counts, and a document drawn twice counts twice.
    """
    counts: list[dict[str, tuple[int, int, int]]] = []
    for pred_bio, gold_bio in zip(predictions_bio, references_bio):
        pred = entities_by_class(pred_bio)
        gold = entities_by_class(gold_bio)
        doc_counts: dict[str, tuple[int, int, int]] = {}
        for class_name in TARGET_CLASSES:
            tp = len(pred[class_name] & gold[class_name])
            fp = len(pred[class_name]) - tp
            fn = len(gold[class_name]) - tp
            doc_counts[class_name] = (tp, fp, fn)
        counts.append(doc_counts)
    return counts


def metrics_from_document_indices(
    per_doc_counts: list[dict[str, tuple[int, int, int]]],
    indices: list[int] | range,
) -> dict[str, float]:
    """Compute micro-F1 and per-class F1 on the given documents.

    Repeated indices count with multiplicity, as the bootstrap needs;
    `range(len(per_doc_counts))` gives the metrics on the whole set.
    """
    class_tp = {c: 0 for c in TARGET_CLASSES}
    class_fp = {c: 0 for c in TARGET_CLASSES}
    class_fn = {c: 0 for c in TARGET_CLASSES}

    for i in indices:
        doc = per_doc_counts[i]
        for c in TARGET_CLASSES:
            tp, fp, fn = doc[c]
            class_tp[c] += tp
            class_fp[c] += fp
            class_fn[c] += fn

    result: dict[str, float] = {}
    for c in TARGET_CLASSES:
        _, _, f1 = prf(class_tp[c], class_fp[c], class_fn[c])
        result[c] = f1

    total_tp = sum(class_tp.values())
    total_fp = sum(class_fp.values())
    total_fn = sum(class_fn.values())
    _, _, micro_f1 = prf(total_tp, total_fp, total_fn)
    result["micro"] = micro_f1
    return result


def full_metrics_from_bio(
    predictions_bio: list[list[str]],
    references_bio: list[list[str]],
) -> dict:
    """Compute full metrics in the format of `compute_entity_metrics`.

    Used to check this extractor against the seqeval values stored in the
    metrics files.
    """
    class_tp = {c: 0 for c in TARGET_CLASSES}
    class_fp = {c: 0 for c in TARGET_CLASSES}
    class_fn = {c: 0 for c in TARGET_CLASSES}

    for pred_bio, gold_bio in zip(predictions_bio, references_bio):
        pred = entities_by_class(pred_bio)
        gold = entities_by_class(gold_bio)
        for c in TARGET_CLASSES:
            tp = len(pred[c] & gold[c])
            class_tp[c] += tp
            class_fp[c] += len(pred[c]) - tp
            class_fn[c] += len(gold[c]) - tp

    per_class: dict[str, dict] = {}
    f1_values: list[float] = []
    for c in TARGET_CLASSES:
        p, r, f1 = prf(class_tp[c], class_fp[c], class_fn[c])
        per_class[c] = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "support": class_tp[c] + class_fn[c],
        }
        f1_values.append(f1)

    total_tp = sum(class_tp.values())
    total_fp = sum(class_fp.values())
    total_fn = sum(class_fn.values())
    micro_p, micro_r, micro_f1 = prf(total_tp, total_fp, total_fn)

    return {
        "precision": micro_p,
        "recall": micro_r,
        "f1": micro_f1,
        "f1_macro": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "support": total_tp + total_fn,
        "per_class": per_class,
    }