"""Inspect the dev predictions of a run: entities and errors per document.

For each document it counts gold entities, predicted entities and exact
matches per class, to show whether the errors are spread evenly or gathered
in a few documents (on the dev set, the length outlier described in the EDA
does not dominate them).
Spans come from `entities_by_class`, with the strict IOB2 semantics of all
project metrics. The gold sequences have no orphan `I-`, but predictions
can: in non-strict mode an `I-X` that continues nothing would still open an
entity, and the counts would no longer match the rest of the project.
Reads the `predictions_dev.json` written by train.py.

Usage:
    python -m src.evaluation.inspect_dev_errors \\
        --predictions outputs/runs/roberta_seed42/predictions_dev.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.data.loader import TARGET_CLASSES
from src.evaluation.entities import entities_by_class


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to the predictions_dev.json file written by train.py.",
    )
    args = parser.parse_args()

    with open(args.predictions) as f:
        docs = json.load(f)

    print(f"Documents in the dev set: {len(docs)}")
    print()

    # Per document: length and gold, predicted, matched entities per class
    per_doc_summary = []
    for d in docs:
        n_tokens = len(d["tokens"])
        gold = entities_by_class(d["gold"])
        pred = entities_by_class(d["predicted"])

        row: dict = {
            "doc_id": d["document_id"],
            "n_tokens": n_tokens,
        }
        for c in TARGET_CLASSES:
            n_gold = len(gold[c])
            n_pred = len(pred[c])
            n_match = len(gold[c] & pred[c])  # Exact matches (same span)
            row[c] = {"gold": n_gold, "pred": n_pred, "match": n_match}
        per_doc_summary.append(row)

    # Longest documents first: if the outlier dominates, the errors gather at
    # the top of the list
    per_doc_summary.sort(key=lambda r: -r["n_tokens"])

    print(f"{'doc_id':>6} {'n_tok':>7} | ", end="")
    for c in TARGET_CLASSES:
        print(f"{c[:4]:>4} g/p/m ", end="")
    print()
    print("-" * 90)
    for row in per_doc_summary:
        print(f"{row['doc_id']:>6} {row['n_tokens']:>7} | ", end="")
        for c in TARGET_CLASSES:
            m = row[c]
            print(f"{m['gold']:>3}/{m['pred']:>3}/{m['match']:>3}  ", end="")
        print()

    # Share of each document in the total errors; an error is an unmatched
    # gold entity (miss) or an unmatched prediction (spurious)
    print()
    print("=== Contribution of each document to the total errors per class ===")
    totals_miss = defaultdict(int)
    totals_spur = defaultdict(int)
    per_doc_errors: list[tuple[int, int, dict[str, int]]] = []
    for row in per_doc_summary:
        errors_by_class: dict[str, int] = {}
        for c in TARGET_CLASSES:
            m = row[c]
            miss = m["gold"] - m["match"]
            spur = m["pred"] - m["match"]
            errors_by_class[c] = miss + spur
            totals_miss[c] += miss
            totals_spur[c] += spur
        per_doc_errors.append((row["doc_id"], row["n_tokens"], errors_by_class))

    for c in TARGET_CLASSES:
        total = totals_miss[c] + totals_spur[c]
        if total == 0:
            continue
        print(f"\n  {c} (miss={totals_miss[c]}, spurious={totals_spur[c]}, tot={total}):")
        sorted_docs = sorted(per_doc_errors, key=lambda r: -r[2][c])
        for doc_id, n_tok, errs in sorted_docs[:5]:
            share = errs[c] / total * 100 if total else 0
            print(f"    doc {doc_id:>3} (n_tok={n_tok:>5}): {errs[c]:>3} errors ({share:5.1f}% of the total)")


if __name__ == "__main__":
    main()