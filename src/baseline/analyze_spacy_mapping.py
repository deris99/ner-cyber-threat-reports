"""Empirical check of the mapping from spaCy labels to project classes.

The baseline maps spaCy ORG to ORG and GPE + LOC to LOC. Two cross tables:
gold -> spaCy (which spaCy label covers the gold entities of each class, the
recall view) and spaCy -> gold (what spaCy entities match, the precision
view, which motivates leaving out labels such as PERSON or NORP). Each gold
entity is `exact`, `partial` (overlap with other boundaries) or `none`; under
the strict metric both of the last two are errors, but for different reasons.

Runs on train and dev only: the mapping is a design choice, and the test set
plays no part in it.

Usage:
    python -m src.baseline.analyze_spacy_mapping
"""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from seqeval.metrics.sequence_labeling import get_entities

from src.baseline.spacy_baseline import (
    SPACY_LABEL_MAP,
    SPACY_MODEL,
    build_doc,
    load_spacy_pipeline,
    spacy_model_metadata,
    spacy_raw_spans,
)
from src.data.loader import TARGET_CLASSES, load_split_with_target_labels
from src.utils.paths import BASELINE_DIR


def _analyze_document(
    gold_bio: list[str],
    spacy_spans: list[tuple[int, int, str]],
    gold_to_spacy: dict,
    spacy_to_gold: dict,
) -> None:
    """Update both cross tables with one document, in place.

    Uses a word -> covering span map, well defined because `doc.ents` never
    overlap, so finding overlaps costs one pass over the entity's words.
    """
    n = len(gold_bio)
    span_at: list[int | None] = [None] * n
    for index, (start, end, _) in enumerate(spacy_spans):
        for i in range(start, end + 1):
            span_at[i] = index

    gold_spans = [(s, e, label) for label, s, e in get_entities(gold_bio)]

    gold_at: list[int | None] = [None] * n
    for index, (start, end, _) in enumerate(gold_spans):
        for i in range(start, end + 1):
            gold_at[i] = index

    # --- gold -> spaCy view ---
    for gold_start, gold_end, gold_class in gold_spans:
        if gold_class not in gold_to_spacy:
            continue
        bucket = gold_to_spacy[gold_class]
        bucket["n_gold"] += 1

        overlapping = {
            span_at[i] for i in range(gold_start, gold_end + 1) if span_at[i] is not None
        }
        if not overlapping:
            bucket["none"] += 1
            continue

        exact_label = next(
            (
                spacy_spans[i][2]
                for i in overlapping
                if (spacy_spans[i][0], spacy_spans[i][1]) == (gold_start, gold_end)
            ),
            None,
        )
        if exact_label is not None:
            bucket["exact"][exact_label] += 1
        else:
            # With several partial overlaps, count the span covering the
            # most words of the gold entity
            best = max(
                overlapping,
                key=lambda i: len(
                    range(
                        max(spacy_spans[i][0], gold_start),
                        min(spacy_spans[i][1], gold_end) + 1,
                    )
                ),
            )
            bucket["partial"][spacy_spans[best][2]] += 1

    # --- spaCy -> gold view ---
    for start, end, spacy_label in spacy_spans:
        bucket = spacy_to_gold.setdefault(
            spacy_label,
            {"n_spans": 0, "exact": Counter(), "partial": Counter(), "none": 0},
        )
        bucket["n_spans"] += 1

        overlapping = {gold_at[i] for i in range(start, end + 1) if gold_at[i] is not None}
        if not overlapping:
            bucket["none"] += 1
            continue

        exact_class = next(
            (
                gold_spans[i][2]
                for i in overlapping
                if (gold_spans[i][0], gold_spans[i][1]) == (start, end)
            ),
            None,
        )
        if exact_class is not None:
            bucket["exact"][exact_class] += 1
        else:
            best = max(
                overlapping,
                key=lambda i: len(
                    range(
                        max(gold_spans[i][0], start), min(gold_spans[i][1], end) + 1
                    )
                ),
            )
            bucket["partial"][gold_spans[best][2]] += 1


def _print_gold_to_spacy(gold_to_spacy: dict) -> None:
    print("\n=== Which spaCy label covers the gold entities ===")
    print("(percentages of the gold entities of each class)")
    for gold_class in TARGET_CLASSES:
        bucket = gold_to_spacy[gold_class]
        total = bucket["n_gold"]
        if total == 0:
            print(f"\n  {gold_class}: no gold entities")
            continue
        print(f"\n  {gold_class} ({total} gold entities):")
        print(f"    {'outcome':<10} {'spaCy label':<16} {'n':>6} {'%':>7}")
        for outcome in ("exact", "partial"):
            for label, count in bucket[outcome].most_common():
                mapped = SPACY_LABEL_MAP.get(label)
                flag = f"  -> {mapped}" if mapped else ""
                print(
                    f"    {outcome:<10} {label:<16} {count:>6} "
                    f"{count / total * 100:>6.1f}%{flag}"
                )
        print(
            f"    {'none':<10} {'-':<16} {bucket['none']:>6} "
            f"{bucket['none'] / total * 100:>6.1f}%"
        )


def _print_spacy_to_gold(spacy_to_gold: dict) -> None:
    print("\n=== What becomes of the spaCy entities ===")
    print(
        f"  {'label':<14} {'n spans':>7} {'mapped to':<11} "
        f"{'exact matches with gold':<40}"
    )
    for label, bucket in sorted(spacy_to_gold.items(), key=lambda kv: -kv[1]["n_spans"]):
        mapped = SPACY_LABEL_MAP.get(label, "—")
        exact = ", ".join(f"{c}:{n}" for c, n in bucket["exact"].most_common(4)) or "—"
        print(f"  {label:<14} {bucket['n_spans']:>7} {mapped:<11} {exact:<40}")
    print(
        "\n  Unmapped labels with many exact matches on a target class: "
        "coverage\n  left unused. Mapped labels with few matches: false "
        "positives\n  introduced by the mapping."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev"],
        choices=["train", "dev", "test"],
        help="Splits to measure on. The default leaves out the test set: the "
        "mapping is a design choice and must not be made looking at it.",
    )
    parser.add_argument("--spacy-model", default=SPACY_MODEL)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=BASELINE_DIR / "spacy_mapping_evidence.json",
    )
    args = parser.parse_args()

    print(f"Loading spaCy ({args.spacy_model})...")
    nlp = load_spacy_pipeline(args.spacy_model)
    print(f"  active components: {nlp.pipe_names}")

    gold_to_spacy: dict = {
        c: {"n_gold": 0, "exact": Counter(), "partial": Counter(), "none": 0}
        for c in TARGET_CLASSES
    }
    spacy_to_gold: dict = {}
    documents_seen = 0

    for split in args.splits:
        documents = load_split_with_target_labels(split)
        print(f"\nSplit {split}: {len(documents)} documents")
        for index, document in enumerate(documents):
            tokens = [t.text for t in document.tokens]
            gold_bio = [t.target_label for t in document.tokens]
            doc = nlp(build_doc(nlp, tokens))
            _analyze_document(
                gold_bio, spacy_raw_spans(doc), gold_to_spacy, spacy_to_gold
            )
            documents_seen += 1
            print(f"  {index + 1}/{len(documents)}", end="\r", flush=True)
        print()

    _print_gold_to_spacy(gold_to_spacy)
    _print_spacy_to_gold(spacy_to_gold)

    # Share of gold entities whose exact span gets a spaCy label mapped to
    # their class, i.e. the recall ceiling of the spaCy component
    conclusion: dict = {}
    for gold_class in TARGET_CLASSES:
        bucket = gold_to_spacy[gold_class]
        total = bucket["n_gold"] or 1
        covered_by_mapping = sum(
            count
            for label, count in bucket["exact"].items()
            if SPACY_LABEL_MAP.get(label) == gold_class
        )
        conclusion[gold_class] = {
            "n_gold": bucket["n_gold"],
            "exact_match_with_mapped_label": covered_by_mapping,
            "rate": round(covered_by_mapping / total, 4),
            "top_spacy_labels_exact": bucket["exact"].most_common(5),
        }

    print("\n=== Recall ceiling implied by the mapping (exact matches) ===")
    for gold_class, block in conclusion.items():
        print(
            f"  {gold_class:<8} {block['exact_match_with_mapped_label']:>5} / "
            f"{block['n_gold']:<5} = {block['rate'] * 100:5.1f}% of gold entities "
            "have an exact span with a label mapped to this class"
        )
    print(
        "\n  For MALWARE and GROUP the value is low by construction: no "
        "spaCy\n  label maps to them, which is why the gazetteer "
        "exists."
    )

    payload = {
        "generated_at": datetime.now().isoformat(),
        "script": "src.baseline.analyze_spacy_mapping",
        "purpose": (
            "Empirical check of the ORG->ORG and GPE+LOC->LOC mapping used "
            "by the baseline. Measured on train and dev; the test set is not "
            "used for this choice."
        ),
        "splits": args.splits,
        "documents_analyzed": documents_seen,
        "spacy_model": spacy_model_metadata(nlp),
        "spacy_label_map": SPACY_LABEL_MAP,
        "gold_to_spacy": {
            gold_class: {
                "n_gold": bucket["n_gold"],
                "exact": dict(bucket["exact"]),
                "partial": dict(bucket["partial"]),
                "none": bucket["none"],
            }
            for gold_class, bucket in gold_to_spacy.items()
        },
        "spacy_to_gold": {
            label: {
                "n_spans": bucket["n_spans"],
                "exact": dict(bucket["exact"]),
                "partial": dict(bucket["partial"]),
                "none": bucket["none"],
            }
            for label, bucket in spacy_to_gold.items()
        },
        "mapping_recall_ceiling": conclusion,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nEvidence saved to {args.output_json}")


if __name__ == "__main__":
    main()