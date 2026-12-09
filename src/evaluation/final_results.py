"""Final test-set results table and significance statement.

Collects the test metrics of the 10 checkpoints (5 per model) as mean ±
sample standard deviation (ddof=1, as for the dev aggregates), adds the
baseline as a reference row and, from the bootstrap output, states which
differences between the two models are significant at 95%. With 34 test
documents the intervals are wide, and the report says so explicitly.

Writes `reports/final_results.md` and `outputs/aggregated/final_results.json`,
which keeps the per-seed values.

Usage:
    python -m src.evaluation.final_results
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.data.loader import TARGET_CLASSES
from src.evaluation.aggregate_seeds import _summarize
from src.utils.paths import AGGREGATED_DIR, REPORTS_DIR, RUNS_DIR, as_project_relative

DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1024)

MODEL_GROUPS: tuple[dict, ...] = (
    {"prefix": "roberta_seed", "label": "RoBERTa-base"},
    {"prefix": "securebert_seed", "label": "SecureBERT"},
)

BASELINE_METRICS = RUNS_DIR / "baseline_spacy_gaz" / "metrics.json"
BOOTSTRAP_JSON = AGGREGATED_DIR / "bootstrap_test.json"

GLOBAL_METRICS = (
    ("f1", "F1 micro"),
    ("f1_macro", "F1 macro"),
    ("precision", "Precision micro"),
    ("recall", "Recall micro"),
)


def _load_group_test_metrics(prefix: str, seeds: list[int]) -> dict:
    """Summarize a model's test metrics over its seeds as mean ± std.

    Reads each run's `metrics_test.json` and skips missing ones with a
    warning. Per-seed values and the per-class supports are kept.
    """
    per_seed: dict[str, dict[int, float]] = {
        "f1": {}, "f1_macro": {}, "precision": {}, "recall": {},
    }
    per_class_seed: dict[str, dict[str, dict[int, float]]] = {
        c: {"precision": {}, "recall": {}, "f1": {}} for c in TARGET_CLASSES
    }
    supports: dict[str, int] = {}
    seeds_used: list[int] = []

    for seed in seeds:
        path = RUNS_DIR / f"{prefix}{seed}" / "metrics_test.json"
        if not path.exists():
            print(f"  [WARN] {path} missing: seed {seed} left out.")
            continue
        with open(path, encoding="utf-8") as f:
            m = json.load(f)["test_metrics_document_level"]
        for k in per_seed:
            per_seed[k][seed] = m[k]
        for c in TARGET_CLASSES:
            for metric in ("precision", "recall", "f1"):
                per_class_seed[c][metric][seed] = m["per_class"][c][metric]
            supports[c] = m["per_class"][c]["support"]
        seeds_used.append(seed)

    def _summ(values: dict[int, float]) -> dict:
        s = _summarize(list(values.values()))
        s["per_seed"] = {str(k): v for k, v in values.items()}
        return s

    return {
        "n_seeds": len(seeds_used),
        "seeds": seeds_used,
        "global": {k: _summ(per_seed[k]) for k in per_seed},
        "per_class": {
            c: {metric: _summ(per_class_seed[c][metric]) for metric in ("precision", "recall", "f1")}
            for c in TARGET_CLASSES
        },
        "supports": supports,
    }


def _load_baseline() -> dict | None:
    if not BASELINE_METRICS.exists():
        print(f"  [note] {BASELINE_METRICS} missing: baseline left out of the table.")
        return None
    with open(BASELINE_METRICS, encoding="utf-8") as f:
        return json.load(f)["metrics_document_level"]["test"]


def _load_bootstrap() -> dict | None:
    if not BOOTSTRAP_JSON.exists():
        print(f"  [note] {BOOTSTRAP_JSON} missing: significance section omitted. "
              "Run 'python -m src.evaluation.bootstrap'.")
        return None
    with open(BOOTSTRAP_JSON, encoding="utf-8") as f:
        return json.load(f)


def _fmt(summary: dict) -> str:
    """Format mean ± std in percentage points."""
    return f"{summary['mean'] * 100:.2f} ± {summary['std'] * 100:.2f}"


def _significance_summary(bootstrap: dict | None) -> dict | None:
    """Reduce the bootstrap payload to the significance information."""
    if bootstrap is None:
        return None
    res = bootstrap["results"]
    out: dict = {
        "confidence_level": bootstrap["meta"]["confidence_level"],
        "orientation": bootstrap["meta"]["difference_orientation"],
        "per_metric": {},
        "significant_metrics": [],
    }
    for k in ["micro"] + list(TARGET_CLASSES):
        b = res[k]
        out["per_metric"][k] = {
            "observed_diff_points": b["observed_diff_points"],
            "ci_low_points": b["ci_low_points"],
            "ci_high_points": b["ci_high_points"],
            "significant": b["significant_at_ci"],
        }
        if b["significant_at_ci"]:
            out["significant_metrics"].append(k)
    return out


def build_markdown(models: dict, baseline: dict | None, bootstrap: dict | None) -> str:
    lines: list[str] = []
    a = lines.append

    a("# Final results on the test set")
    a("")
    a("Strict entity-level evaluation (micro-F1, IOB2 scheme) on the test set, "
      "never used for selection. For the fine-tuned models the values are mean ± "
      "sample standard deviation over the five seeds; the rule-based baseline "
      "has no seeds and reports a single value.")
    a("")

    labels = list(models.keys())

    # --- Global table ---
    a("## Global metrics")
    a("")
    header = "| Metric | " + " | ".join(labels)
    if baseline is not None:
        header += " | Baseline"
    header += " |"
    a(header)
    a("|" + "---|" * (len(labels) + (2 if baseline is not None else 1)))
    for key, label in GLOBAL_METRICS:
        cells = [_fmt(models[m]["global"][key]) for m in labels]
        row = f"| {label} | " + " | ".join(cells)
        if baseline is not None:
            row += f" | {baseline[key] * 100:.2f}"
        row += " |"
        a(row)
    a("")

    # --- Per class, one block per model ---
    a("## Metrics per class")
    a("")
    for m in labels:
        a(f"### {m}")
        a("")
        a("| Class | Precision | Recall | F1 | Support |")
        a("|---|---|---|---|---|")
        for c in TARGET_CLASSES:
            pc = models[m]["per_class"][c]
            a(f"| {c} | {_fmt(pc['precision'])} | {_fmt(pc['recall'])} "
              f"| {_fmt(pc['f1'])} | {models[m]['supports'][c]} |")
        a("")

    # The baseline has no seeds: a single value, without ± std
    if baseline is not None:
        a("### Baseline (spaCy + gazetteer)")
        a("")
        a("System without seeds: a single value, without standard deviation.")
        a("")
        a("| Class | Precision | Recall | F1 | Support |")
        a("|---|---|---|---|---|")
        for c in TARGET_CLASSES:
            pc = baseline["per_class"][c]
            a(f"| {c} | {pc['precision'] * 100:.2f} | {pc['recall'] * 100:.2f} "
              f"| {pc['f1'] * 100:.2f} | {pc['support']} |")
        a("")

    # --- Significance (from the bootstrap) ---
    a("## Significance of the SecureBERT − RoBERTa difference")
    a("")
    if bootstrap is not None:
        meta = bootstrap["meta"]
        res = bootstrap["results"]
        ci_pct = int(meta["confidence_level"] * 100)
        a(f"Confidence intervals at {ci_pct}% for the F1 difference "
          f"(**{meta['candidate_model']} − {meta['reference_model']}**), estimated with "
          f"a document-level bootstrap on {meta['n_documents']} test "
          f"documents ({meta['n_bootstrap']} resamples). The difference is in "
          f"percentage points; a positive value means an advantage for "
          f"{meta['candidate_model']}. A difference is **significant** only if "
          f"the interval does not contain zero.")
        a("")
        a(f"| Metric | Observed Δ (pts) | CI {ci_pct}% | Significant |")
        a("|---|---|---|---|")
        order = [("micro", "F1 micro")] + [(c, c) for c in TARGET_CLASSES]
        for key, label in order:
            b = res[key]
            ci_str = f"[{b['ci_low_points']:+.2f}, {b['ci_high_points']:+.2f}]"
            verdict = "yes" if b["significant_at_ci"] else "no"
            a(f"| {label} | {b['observed_diff_points']:+.2f} | {ci_str} | {verdict} |")
        a("")

        significant = [label for key, label in order if res[key]["significant_at_ci"]]
        if significant:
            a("At " + f"{ci_pct}%" + " the differences are significant on: "
              + ", ".join(significant) + ". On the other metrics the interval "
              "contains zero and the difference cannot be told apart from "
              "sampling noise: on those metrics the data do not allow preferring "
              "one model over the other.")
        else:
            a(f"At {ci_pct}% **no** difference between the two models is "
              "significant: every confidence interval contains zero. With the "
              "number of test documents available, the data do not allow "
              "declaring one model better than the other, neither on the global F1 "
              "nor on a single class. The differences between the means are "
              "indicative, not a verdict.")
        a("")
    else:
        a("*Bootstrap not available: run "
          "`python -m src.evaluation.bootstrap` and regenerate this document to "
          "fill this section.*")
        a("")

    a("---")
    a("")
    a("**Sources.** Per-seed metrics from `outputs/runs/<run>/metrics_test.json`; "
      "baseline from `outputs/runs/baseline_spacy_gaz/metrics.json`; confidence "
      "intervals from `outputs/aggregated/bootstrap_test.json`. Machine-readable "
      "aggregate in `outputs/aggregated/final_results.json`.")
    a("")
    a("To regenerate this document: `python -m src.evaluation.final_results`.")
    a("")
    return "\n".join(lines)


def _print_summary(models: dict, baseline: dict | None, bootstrap: dict | None) -> None:
    """Print the final table."""
    print("\n" + "=" * 72)
    print(" Final results on the test set (F1 micro / macro, mean ± std)")
    print("=" * 72)
    for label, summary in models.items():
        g = summary["global"]
        print(
            f" {label:<14} "
            f"micro {g['f1']['mean'] * 100:5.2f} ± {g['f1']['std'] * 100:4.2f}   "
            f"macro {g['f1_macro']['mean'] * 100:5.2f} ± {g['f1_macro']['std'] * 100:4.2f}   "
            f"(seed: {summary['seeds']})"
        )
    if baseline is not None:
        print(
            f" {'Baseline':<14} "
            f"micro {baseline['f1'] * 100:5.2f}          "
            f"macro {baseline['f1_macro'] * 100:5.2f}"
        )

    if bootstrap is not None:
        ci = int(bootstrap["meta"]["confidence_level"] * 100)
        sig = [
            k for k in (["micro"] + list(TARGET_CLASSES))
            if bootstrap["results"][k]["significant_at_ci"]
        ]
        if sig:
            print(f"\n Significant differences at {ci}%: {', '.join(sig)}")
        else:
            print(f"\n No significant difference at {ci}% "
                  "(every confidence interval includes zero).")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--report", type=Path, default=REPORTS_DIR / "final_results.md"
    )
    parser.add_argument(
        "--output-json", type=Path, default=AGGREGATED_DIR / "final_results.json"
    )
    args = parser.parse_args()

    models: dict[str, dict] = {}
    for group in MODEL_GROUPS:
        print(f"Loading test metrics: {group['label']}")
        summary = _load_group_test_metrics(group["prefix"], args.seeds)
        if summary["n_seeds"] == 0:
            print(f"  [WARN] No test runs for {group['label']}: model left out.")
            continue
        models[group["label"]] = summary

    if not models:
        raise RuntimeError(
            "No test metrics found. Run "
            "'python -m src.evaluation.evaluate_test --all' first."
        )

    baseline = _load_baseline()
    bootstrap = _load_bootstrap()

    markdown = build_markdown(models, baseline, bootstrap)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(markdown)
    print(f"\nFinal table saved to {args.report}")

    # Keeps the per-seed values and the significance summary, so the table can
    # be rebuilt without the metrics files or the bootstrap
    payload = {
        "created_at": datetime.now().isoformat(),
        "description": (
            "Final results on the test set: mean ± sample standard deviation "
            "(ddof=1) over the seeds for each fine-tuned model, the rule-based "
            "baseline as a single-value reference, and a summary of the "
            "bootstrap confidence intervals for the difference between the two "
            "models. The test set was not used for any selection."
        ),
        "seeds_requested": args.seeds,
        "models": models,
        "baseline": baseline,
        "bootstrap_source": (
            as_project_relative(BOOTSTRAP_JSON) if bootstrap is not None else None
        ),
        "significance": _significance_summary(bootstrap),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Machine-readable aggregate saved to {args.output_json}")

    _print_summary(models, baseline, bootstrap)


if __name__ == "__main__":
    main()