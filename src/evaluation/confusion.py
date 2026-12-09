"""Entity-level confusion matrix and error breakdown on the test set.

The matrix has predicted classes as rows and gold classes as columns, on exact
boundaries only; an extra 'missed' row holds gold entities with no exact
match and an extra 'spurious' column holds predictions with no exact match.
The breakdown also looks at partial overlaps and puts every error in one
category: type (exact span, wrong class), boundary (overlapping span, other
boundaries), missed (no overlapping prediction), spurious (no overlapping
gold). Matrices use each model's best dev seed, since integer counts from a
real model read better than averages; the breakdown is also averaged over
the 5 seeds. Everything is read from the saved predictions.

Usage:
    python -m src.evaluation.confusion
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data.loader import TARGET_CLASSES
from src.evaluation.entities import extract_entities_strict
from src.utils.paths import (
    AGGREGATED_DIR,
    PREDICTIONS_DIR,
    REPORTS_DIR,
    RUNS_DIR,
    as_project_relative,
)

DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1024)

MODEL_GROUPS: tuple[dict, ...] = (
    {
        "prefix": "roberta_seed",
        "label": "RoBERTa-base",
        "aggregate": AGGREGATED_DIR / "roberta_dev.json",
    },
    {
        "prefix": "securebert_seed",
        "label": "SecureBERT",
        "aggregate": AGGREGATED_DIR / "securebert_dev.json",
    },
)

BASELINE_PREDICTIONS = RUNS_DIR / "baseline_spacy_gaz" / "predictions_test.json"

ERROR_CATEGORIES = ("type", "boundary", "missed", "spurious")


def _load_predictions(path: Path) -> tuple[list[list[str]], list[list[str]]]:
    """Load (predicted, gold) sequences per document from a prediction file."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    preds = [d["predicted"] for d in data]
    gold = [d["gold"] for d in data]
    return preds, gold


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Return True if two spans (inclusive bounds) share at least one word."""
    return a[0] <= b[1] and b[0] <= a[1]


def build_confusion_matrix(
    predictions_bio: list[list[str]],
    references_bio: list[list[str]],
) -> dict:
    """Build the exact-boundary matrix with its 'missed' and 'spurious' margins."""
    rows = list(TARGET_CLASSES) + ["missed"]
    cols = list(TARGET_CLASSES) + ["spurious"]
    matrix = {r: {c: 0 for c in cols} for r in rows}

    for pred_bio, gold_bio in zip(predictions_bio, references_bio):
        gold_span = {(s, e): lab for lab, s, e in extract_entities_strict(gold_bio)}
        pred_span = {(s, e): lab for lab, s, e in extract_entities_strict(pred_bio)}

        for (s, e), pred_label in pred_span.items():
            if (s, e) in gold_span:
                matrix[pred_label][gold_span[(s, e)]] += 1
            else:
                matrix[pred_label]["spurious"] += 1

        for (s, e), gold_label in gold_span.items():
            if (s, e) not in pred_span:
                matrix["missed"][gold_label] += 1

    return {"rows": rows, "cols": cols, "matrix": matrix}


def build_error_breakdown(
    predictions_bio: list[list[str]],
    references_bio: list[list[str]],
) -> dict:
    """Split the errors into type, boundary, missed and spurious, once each.

    type and boundary are counted on the predicted side (exact span with the
    wrong class; overlap without an exact match), spurious is a prediction
    overlapping no gold, missed a gold entity overlapping no prediction.
    'correct' is reported for context.
    """
    correct = type_err = boundary = missed = spurious = 0

    for pred_bio, gold_bio in zip(predictions_bio, references_bio):
        gold_ents = extract_entities_strict(gold_bio)
        pred_ents = extract_entities_strict(pred_bio)
        gold_span = {(s, e): lab for lab, s, e in gold_ents}
        pred_span = {(s, e): lab for lab, s, e in pred_ents}
        gold_intervals = [(s, e) for _, s, e in gold_ents]
        pred_intervals = [(s, e) for _, s, e in pred_ents]

        # Predicted side
        for lab, s, e in pred_ents:
            if (s, e) in gold_span:
                if gold_span[(s, e)] == lab:
                    correct += 1
                else:
                    type_err += 1
            elif any(_spans_overlap((s, e), gi) for gi in gold_intervals):
                boundary += 1
            else:
                spurious += 1

        # Gold side: partially overlapped gold entities are already counted as
        # 'boundary' on the predicted side
        for lab, s, e in gold_ents:
            if (s, e) in pred_span:
                continue
            if not any(_spans_overlap((s, e), pi) for pi in pred_intervals):
                missed += 1

    counts = {
        "correct": correct,
        "type": type_err,
        "boundary": boundary,
        "missed": missed,
        "spurious": spurious,
    }
    total_errors = type_err + boundary + missed + spurious
    pct = {
        cat: round(counts[cat] / total_errors * 100, 2) if total_errors else 0.0
        for cat in ERROR_CATEGORIES
    }
    counts["total_errors"] = total_errors
    return {"counts": counts, "pct_of_errors": pct}


def _breakdown_over_seeds(prefix: str, seeds: list[int]) -> dict:
    """Return mean ± std of the error percentages over the available seeds."""
    per_seed_pct: dict[str, list[float]] = {cat: [] for cat in ERROR_CATEGORIES}
    seeds_used: list[int] = []
    for seed in seeds:
        path = PREDICTIONS_DIR / f"{prefix}{seed}_test.json"
        if not path.exists():
            continue
        preds, gold = _load_predictions(path)
        bd = build_error_breakdown(preds, gold)["pct_of_errors"]
        for cat in ERROR_CATEGORIES:
            per_seed_pct[cat].append(bd[cat])
        seeds_used.append(seed)

    summary: dict[str, dict] = {}
    for cat in ERROR_CATEGORIES:
        vals = per_seed_pct[cat]
        summary[cat] = {
            "mean": round(float(np.mean(vals)), 2) if vals else None,
            "std": round(float(np.std(vals, ddof=1)), 2) if len(vals) >= 2 else 0.0,
        }
    return {"seeds_used": seeds_used, "pct_of_errors": summary}


def _best_seed_from_aggregate(path: Path) -> int | None:
    """Read the best seed (dev macro-F1) from the multi-seed aggregate."""
    if not path.exists():
        print(f"  [WARN] {path} missing: cannot determine the best seed.")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)["best_seed"]["seed"]


# The matrix margins include boundary errors, unlike the 'missed' and
# 'spurious' categories of the breakdown, so the tables use other names. The
# JSON keys stay as they are because figures.py reads them.
MATRIX_DISPLAY_LABELS = {
    "missed": "unmatched gold",
    "spurious": "unmatched pred.",
}


def _matrix_to_markdown(confusion: dict) -> list[str]:
    rows = confusion["rows"]
    cols = confusion["cols"]
    matrix = confusion["matrix"]

    def label(name: str) -> str:
        return MATRIX_DISPLAY_LABELS.get(name, name)

    lines = ["| pred \\ gold | " + " | ".join(label(c) for c in cols) + " |"]
    lines.append("|" + "---|" * (len(cols) + 1))
    for r in rows:
        cells = " | ".join(str(matrix[r][c]) for c in cols)
        lines.append(f"| **{label(r)}** | {cells} |")
    return lines


def build_markdown(entries: list[dict], seed_breakdowns: dict) -> str:
    lines: list[str] = []
    a = lines.append

    a("# Error analysis on the test set")
    a("")
    a("Entity-level confusion matrix and error breakdown of the two "
      "fine-tuned models and of the rule-based baseline. The matrices use the "
      "**best seed** of each model (the one selected on dev by F1 "
      "macro), because integer counts from a real model read better than "
      "fractional averages.")
    a("")
    a("**How to read the matrix.** Rows are the predicted class, columns the "
      "gold class, on exact boundaries only. The diagonal holds the correct "
      "entities; off-diagonal cells are *type errors* (right boundaries, wrong "
      "class). The `unmatched gold` row holds the gold entities not found with "
      "exact boundaries (false negatives); the `unmatched pred.` column holds "
      "the predicted entities with no gold at exact boundaries (false positives).")
    a("")
    a("**Do not read the two tables against each other.** The margin row and "
      "column of the matrix **also** include boundary errors, which the "
      "breakdown under each matrix counts in a category of their own "
      "(`boundary`). The two tables are therefore not comparable cell by "
      "cell: the margin column total equals the spurious predictions **plus** "
      "the boundary errors, and the margin row total the undetected gold "
      "entities **plus** the gold entities involved in a boundary error.")
    a("")

    for entry in entries:
        a(f"## {entry['label']}")
        a("")
        seed_note = (
            f"best seed = {entry['seed']}" if entry["seed"] is not None else "system without seeds"
        )
        a(f"*Source: `{entry['source']}` ({seed_note}).*")
        a("")
        a(f"Gold entities: {entry['totals']['gold_entities']} · "
          f"predicted: {entry['totals']['pred_entities']} · "
          f"correct (span+class): {entry['totals']['correct']}.")
        a("")
        a("### Confusion matrix")
        a("")
        lines.extend(_matrix_to_markdown(entry["confusion"]))
        a("")
        a("### Error breakdown")
        a("")
        bd = entry["breakdown"]
        a("| Category | Count | % errors |")
        a("|---|---|---|")
        for cat in ERROR_CATEGORIES:
            a(f"| {cat} | {bd['counts'][cat]} | {bd['pct_of_errors'][cat]:.2f} |")
        a(f"| **total errors** | {bd['counts']['total_errors']} | 100.00 |")
        a("")

    # Stability across seeds for the two transformers
    a("## Error profile averaged over the seeds (fine-tuned models only)")
    a("")
    a("Percentages of all errors, mean ± standard deviation over the "
      "five seeds. It checks that the profile differences between the two "
      "models do not depend on the single seed shown in the matrices above.")
    a("")
    header = "| Category | " + " | ".join(seed_breakdowns.keys()) + " |"
    a(header)
    a("|" + "---|" * (len(seed_breakdowns) + 1))
    for cat in ERROR_CATEGORIES:
        cells = []
        for label in seed_breakdowns:
            s = seed_breakdowns[label]["pct_of_errors"][cat]
            cells.append(f"{s['mean']:.2f} ± {s['std']:.2f}" if s["mean"] is not None else "—")
        a(f"| {cat} | " + " | ".join(cells) + " |")
    a("")
    a("---")
    a("")
    a("To regenerate this document: `python -m src.evaluation.confusion`")
    a("")
    return "\n".join(lines)


def _totals(confusion: dict, breakdown: dict) -> dict:
    matrix = confusion["matrix"]
    classes = TARGET_CLASSES
    gold_total = sum(matrix[r][c] for r in classes for c in classes)
    gold_total += sum(matrix["missed"][c] for c in classes)
    pred_total = sum(matrix[r][c] for r in classes for c in classes)
    pred_total += sum(matrix[r]["spurious"] for r in classes)
    return {
        "gold_entities": gold_total,
        "pred_entities": pred_total,
        "correct": breakdown["counts"]["correct"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--report", type=Path, default=REPORTS_DIR / "error_breakdown.md"
    )
    args = parser.parse_args()

    entries: list[dict] = []
    seed_breakdowns: dict[str, dict] = {}

    for group in MODEL_GROUPS:
        best_seed = _best_seed_from_aggregate(group["aggregate"])
        if best_seed is None:
            continue
        pred_path = PREDICTIONS_DIR / f"{group['prefix']}{best_seed}_test.json"
        if not pred_path.exists():
            print(f"  [WARN] {pred_path} missing: {group['label']} skipped.")
            continue

        preds, gold = _load_predictions(pred_path)
        confusion = build_confusion_matrix(preds, gold)
        breakdown = build_error_breakdown(preds, gold)
        entry = {
            "label": group["label"],
            "seed": best_seed,
            "source": as_project_relative(pred_path),
            "confusion": confusion,
            "breakdown": breakdown,
            "totals": _totals(confusion, breakdown),
        }
        entries.append(entry)
        seed_breakdowns[group["label"]] = _breakdown_over_seeds(group["prefix"], args.seeds)

        out_json = AGGREGATED_DIR / f"confusion_{group['prefix'].replace('_seed', '')}.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": group["label"],
                    "seed": best_seed,
                    "created_at": datetime.now().isoformat(),
                    **entry,
                },
                f,
                indent=2,
            )
        print(f"  {group['label']}: confusion -> {out_json}")

    # The baseline has no seeds
    if BASELINE_PREDICTIONS.exists():
        preds, gold = _load_predictions(BASELINE_PREDICTIONS)
        confusion = build_confusion_matrix(preds, gold)
        breakdown = build_error_breakdown(preds, gold)
        entries.append(
            {
                "label": "Baseline (spaCy + gazetteer)",
                "seed": None,
                "source": as_project_relative(BASELINE_PREDICTIONS),
                "confusion": confusion,
                "breakdown": breakdown,
                "totals": _totals(confusion, breakdown),
            }
        )
    else:
        print(f"  [note] {BASELINE_PREDICTIONS} missing: baseline left out of the report.")

    if not entries:
        raise RuntimeError("No model to analyze: run evaluate_test first.")

    markdown = build_markdown(entries, seed_breakdowns)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(markdown)
    print(f"\nReport saved to {args.report}")


if __name__ == "__main__":
    main()