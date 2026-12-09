"""Compare two models on the dev set from their multi-seed aggregates.

Writes `reports/dev_comparison.md` and `outputs/aggregated/dev_comparison.json`;
the Markdown is rendered from the JSON payload. The comparison is
descriptive: mean differences with the seed-to-seed spread, no p-values or
confidence intervals (the bootstrap on the test set provides those). The dev
set also selected each run's best checkpoint, so both models are optimistic
here. The script first checks that seeds, hyperparameters and gold set are
the same, and reports the outcome at the top of the Markdown.

Usage:
    python -m src.evaluation.compare_models \\
        --baseline outputs/aggregated/roberta_dev.json \\
        --candidate outputs/aggregated/securebert_dev.json
"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

from src.data.loader import TARGET_CLASSES
from src.evaluation.aggregate_seeds import ENV_KEYS_TO_CHECK, HP_KEYS_TO_CHECK
from src.utils.paths import AGGREGATED_DIR, REPORTS_DIR, checkpoint_label

# (level, metric, label) in table order; level and metric index the aggregate
GLOBAL_METRICS: tuple[tuple[str, str, str], ...] = (
    ("micro", "f1", "F1 micro"),
    ("macro", "f1", "F1 macro"),
    ("micro", "precision", "Precision micro"),
    ("micro", "recall", "Recall micro"),
    ("macro", "precision", "Precision macro"),
    ("macro", "recall", "Recall macro"),
)

# The hyperparameter and environment keys are imported from aggregate_seeds,
# so the cross-model check stays in step with the within-group one


def _load_aggregate(path: Path) -> dict:
    """Load a multi-seed aggregate, failing clearly if it was never produced."""
    if not path.exists():
        raise FileNotFoundError(
            f"Aggregate file not found: {path}. "
            "Run src.evaluation.aggregate_seeds for this model first."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _stats_global(agg: dict, level: str, metric: str) -> dict:
    """Return the statistics of a global (micro or macro) metric."""
    return agg["aggregated_metrics_dev"][level][metric]


def _stats_class(agg: dict, class_name: str, metric: str) -> dict:
    """Return the statistics of a per-class metric."""
    return agg["aggregated_metrics_dev"]["per_class"][class_name][metric]


def _pooled_std(stats_a: dict, stats_b: dict) -> float | None:
    """Return the pooled seed-to-seed std of the two groups, in points.

    Assumes similar variances (not tested). It only gives a scale to the mean
    difference: a gap of 1.2 points means little until one knows whether the
    seeds of one model vary by 0.5 or by 7. None with fewer than 2 runs.
    """
    n_a, n_b = stats_a["n"], stats_b["n"]
    if n_a < 2 or n_b < 2:
        return None
    var_pooled = (
        (n_a - 1) * (stats_a["std"] ** 2) + (n_b - 1) * (stats_b["std"] ** 2)
    ) / (n_a + n_b - 2)
    return math.sqrt(var_pooled) * 100.0


def _paired_deltas(stats_a: dict, stats_b: dict) -> dict:
    """Return the seed-by-seed differences between the models, in points.

    Shared seeds do not make the runs paired: the starting weights differ by
    design, and the two tokenizers split the training documents into different
    numbers of windows, so the batches differ as well. `candidate_wins` counts
    the seeds where the candidate is ahead, which a single large win cannot
    hide.
    """
    per_seed_a: dict[str, float] = stats_a.get("per_seed", {})
    per_seed_b: dict[str, float] = stats_b.get("per_seed", {})
    common_seeds = sorted(
        set(per_seed_a.keys()) & set(per_seed_b.keys()), key=lambda s: int(s)
    )

    deltas = {
        seed: (per_seed_b[seed] - per_seed_a[seed]) * 100.0 for seed in common_seeds
    }
    values = list(deltas.values())

    if not values:
        return {
            "per_seed_delta_points": {},
            "mean_points": None,
            "std_points": None,
            "n": 0,
            "candidate_wins": 0,
        }

    mean_delta = sum(values) / len(values)
    if len(values) >= 2:
        variance = sum((v - mean_delta) ** 2 for v in values) / (len(values) - 1)
        std_delta = math.sqrt(variance)
    else:
        std_delta = 0.0

    return {
        "per_seed_delta_points": {s: round(v, 2) for s, v in deltas.items()},
        "mean_points": round(mean_delta, 2),
        "std_points": round(std_delta, 2),
        "n": len(values),
        "candidate_wins": sum(1 for v in values if v > 0),
    }


def _compare_stats(stats_a: dict, stats_b: dict) -> dict:
    """Compare one metric: both models' statistics, mean gap, pooled std, pairs.

    Differences are in percentage points, oriented as candidate − baseline:
    positive means the candidate does better.
    """
    delta_points = (stats_b["mean"] - stats_a["mean"]) * 100.0
    pooled = _pooled_std(stats_a, stats_b)

    return {
        "baseline": stats_a,
        "candidate": stats_b,
        "delta_points": round(delta_points, 2),
        "pooled_std_points": round(pooled, 2) if pooled is not None else None,
        # A readability aid, not a test statistic: below 1 the gap is smaller
        # than the seed noise of a single model
        "delta_over_pooled_std": (
            round(delta_points / pooled, 2)
            if pooled not in (None, 0.0)
            else None
        ),
        "paired": _paired_deltas(stats_a, stats_b),
    }


def check_comparability(agg_a: dict, agg_b: dict) -> dict:
    """Check that the two aggregates differ only in the model.

    Seeds, hyperparameters and gold supports must match. Environment
    differences (e.g. a field left empty in an early run) are reported but do
    not affect the verdict, since the metrics do not depend on them.
    """
    seeds_a = sorted(agg_a["aggregation"]["seeds_included"])
    seeds_b = sorted(agg_b["aggregation"]["seeds_included"])
    seeds_ok = seeds_a == seeds_b

    hp_a = agg_a["hyperparameters_consistency"]["shared_hyperparameters"]
    hp_b = agg_b["hyperparameters_consistency"]["shared_hyperparameters"]
    hp_diffs = {
        key: {"baseline": hp_a.get(key), "candidate": hp_b.get(key)}
        for key in HP_KEYS_TO_CHECK
        if hp_a.get(key) != hp_b.get(key)
    }

    env_a = agg_a["environment_consistency"]["shared_environment"]
    env_b = agg_b["environment_consistency"]["shared_environment"]
    env_diffs = {
        key: {"baseline": env_a.get(key), "candidate": env_b.get(key)}
        for key in ENV_KEYS_TO_CHECK
        if env_a.get(key) != env_b.get(key)
    }

    supports_a = agg_a["aggregated_metrics_dev"]["supports"]
    supports_b = agg_b["aggregated_metrics_dev"]["supports"]
    supports_ok = supports_a == supports_b

    # Within-group consistency, already computed by the aggregator
    internal_hp_ok = (
        agg_a["hyperparameters_consistency"]["consistent"]
        and agg_b["hyperparameters_consistency"]["consistent"]
    )

    return {
        "comparable": bool(seeds_ok and not hp_diffs and supports_ok and internal_hp_ok),
        "checks": {
            "same_seeds": seeds_ok,
            "same_hyperparameters": not hp_diffs,
            "same_gold_supports": supports_ok,
            "internal_hyperparameter_consistency": internal_hp_ok,
            "same_environment_metadata": not env_diffs,
        },
        "seeds": {"baseline": seeds_a, "candidate": seeds_b},
        "shared_hyperparameters": hp_b if not hp_diffs else None,
        "hyperparameter_differences": hp_diffs,
        "environment_differences": env_diffs,
        "supports": supports_b if supports_ok else {"baseline": supports_a, "candidate": supports_b},
        "note": (
            "The 'comparable' verdict covers seeds, hyperparameters, gold set "
            "and the internal consistency of each group of runs. Differences in "
            "environment metadata are reported for transparency but do not "
            "enter the verdict: they play no part in computing the metrics."
        ),
    }

def _relativize_checkpoint(best_seed: dict) -> dict:
    """Copy the best_seed block with the checkpoint reduced to its name.

    Aggregates already store `<run>/<checkpoint-N>`; `checkpoint_label` is
    idempotent and also shortens an absolute path, so no local path reaches
    the report.
    """
    if "checkpoint_path" not in best_seed:
        return best_seed
    relativized = dict(best_seed)
    relativized["checkpoint_path"] = checkpoint_label(best_seed["checkpoint_path"])
    return relativized

def build_payload(
    agg_a: dict,
    agg_b: dict,
    label_a: str,
    label_b: str,
    path_a: Path,
    path_b: Path,
) -> dict:
    """Build the comparison payload, the single source of the Markdown report."""
    global_metrics: dict = {}
    for level, metric, label in GLOBAL_METRICS:
        key = f"{metric}_{level}"
        global_metrics[key] = {
            "display_name": label,
            **_compare_stats(
                _stats_global(agg_a, level, metric),
                _stats_global(agg_b, level, metric),
            ),
        }

    per_class: dict = {}
    for class_name in TARGET_CLASSES:
        per_class[class_name] = {
            "support": agg_b["aggregated_metrics_dev"]["supports"][class_name],
        }
        for metric in ("f1", "precision", "recall"):
            per_class[class_name][metric] = _compare_stats(
                _stats_class(agg_a, class_name, metric),
                _stats_class(agg_b, class_name, metric),
            )

    return {
        "comparison": {
            "baseline_label": label_a,
            "candidate_label": label_b,
            "delta_orientation": "candidate − baseline (percentage points)",
            "evaluation_split": "dev",
            "generated_at": datetime.now().isoformat(),
            "sources": {"baseline": str(path_a), "candidate": str(path_b)},
        },
        "comparability": check_comparability(agg_a, agg_b),
        "global_metrics": global_metrics,
        "per_class": per_class,
        "cost": {
            "training_seconds": {
                "baseline": agg_a["training_time_stats"],
                "candidate": agg_b["training_time_stats"],
            },
            "vram_peak_mb": {
                "baseline": agg_a["vram_peak_stats"],
                "candidate": agg_b["vram_peak_stats"],
            },
        },
        "best_seed": {
            "baseline": _relativize_checkpoint(agg_a["best_seed"]),
            "candidate": _relativize_checkpoint(agg_b["best_seed"]),
        },
        "sanity_check_summary": {
            "baseline": agg_a["sanity_check_summary"],
            "candidate": agg_b["sanity_check_summary"],
        },
        "notes": (
            "Descriptive comparison on the dev set. No significance test: "
            "the reported differences come without confidence intervals "
            "and do not support conclusions about one model being better "
            "than the other. The dev set is the same set used to select "
            "the best checkpoint of each run: the metrics are "
            "optimistically biased for both models."
        ),
    }


def _pm(stats: dict) -> str:
    """Format 'mean ± std' in percentage points for the Markdown tables."""
    return f"{stats['mean'] * 100:.2f} ± {stats['std'] * 100:.2f}"


def _ratio(value: float | None) -> str:
    """Format the Δ/σ ratio, with '—' when it cannot be computed."""
    return f"{value:+.2f}" if value is not None else "—"


def build_markdown(payload: dict) -> str:
    """Render the Markdown report from the payload.

    The report states what was compared, under which conditions and with
    which uncertainty, and ends with what the numbers do not show.
    """
    cmp_info = payload["comparison"]
    label_a = cmp_info["baseline_label"]
    label_b = cmp_info["candidate_label"]
    comparability = payload["comparability"]

    lines: list[str] = []
    a = lines.append

    a(f"# Dev set comparison: {label_a} vs {label_b}")
    a("")
    a(
        "> Generated by `src/evaluation/compare_models.py`. "
        "Do not edit by hand: regenerate it with the command at the end."
    )
    a("")
    a(f"- Generated on: `{cmp_info['generated_at']}`")
    a(f"- Evaluation split: **{cmp_info['evaluation_split']}**")
    a(f"- Reference (baseline): **{label_a}**, `{cmp_info['sources']['baseline']}`")
    a(f"- Candidate: **{label_b}**, `{cmp_info['sources']['candidate']}`")
    a(f"- Orientation of the differences: {cmp_info['delta_orientation']}")
    a("")
    a(
        "All metrics are strict entity-level (exact span + class), "
        "computed on word-level predictions obtained by aggregating the "
        "sliding-window chunks. Each value is mean ± sample standard deviation "
        "over runs that differ only in the random seed."
    )
    a("")

    # --- Comparability conditions ------------------------------------------
    a("## 1. Comparability conditions")
    a("")
    verdict = (
        "The two experiments are comparable: only the model changes."
        if comparability["comparable"]
        else "WARNING: the two experiments are not fully comparable. "
        "See the differences listed below before reading the tables."
    )
    a(f"**{verdict}**")
    a("")
    a("| Check | Outcome |")
    a("|---|---|")
    check_labels = {
        "same_seeds": "Same seeds in both groups of runs",
        "same_hyperparameters": "Same hyperparameters",
        "same_gold_supports": "Same gold set (identical per-class support)",
        "internal_hyperparameter_consistency": "Consistent hyperparameters within each group",
        "same_environment_metadata": "Same environment metadata",
    }
    for key, ok in comparability["checks"].items():
        a(f"| {check_labels.get(key, key)} | {'OK' if ok else 'DIVERGENT'} |")
    a("")

    if comparability["shared_hyperparameters"]:
        a("Hyperparameters shared by the runs of both models:")
        a("")
        a("| Hyperparameter | Value |")
        a("|---|---|")
        for key, value in comparability["shared_hyperparameters"].items():
            a(f"| `{key}` | {value} |")
        a("")

    if comparability["hyperparameter_differences"]:
        a("Hyperparameter differences between the two models:")
        a("")
        a(f"| Hyperparameter | {label_a} | {label_b} |")
        a("|---|---|---|")
        for key, values in comparability["hyperparameter_differences"].items():
            a(f"| `{key}` | {values['baseline']} | {values['candidate']} |")
        a("")

    if comparability["environment_differences"]:
        a(
            "Differences in environment metadata (reported for transparency; "
            "they play no part in computing the metrics):"
        )
        a("")
        a(f"| Field | {label_a} | {label_b} |")
        a("|---|---|---|")
        for key, values in comparability["environment_differences"].items():
            a(f"| `{key}` | {values['baseline']} | {values['candidate']} |")
        a("")

    seeds = comparability["seeds"]["candidate"]
    a(f"Seeds included: `{seeds}` (N = {len(seeds)} runs per model).")
    a("")

    # --- Global metrics ------------------------------------------------------
    a("## 2. Global metrics on the dev set")
    a("")
    a(f"| Metric | {label_a} | {label_b} | Δ | Δ/σ | Seeds won by {label_b} |")
    a("|---|---|---|---|---|---|")
    for level, metric, label in GLOBAL_METRICS:
        block = payload["global_metrics"][f"{metric}_{level}"]
        paired = block["paired"]
        a(
            f"| {label} | {_pm(block['baseline'])} | {_pm(block['candidate'])} "
            f"| {block['delta_points']:+.2f} | {_ratio(block['delta_over_pooled_std'])} "
            f"| {paired['candidate_wins']}/{paired['n']} |"
        )
    a("")
    a(
        "`Δ` is the difference between the means in percentage points. `Δ/σ` "
        "is the same difference in units of the pooled standard deviation "
        "across seeds: below 1 in absolute value, the difference is smaller "
        "than the noise the same model produces when only the initialization "
        "changes. It is not a test statistic."
    )
    a("")

    # --- Per-class F1 --------------------------------------------------------
    a("## 3. F1 per class")
    a("")
    a(f"| Class | Support | {label_a} | {label_b} | Δ | Δ/σ | Seeds won by {label_b} |")
    a("|---|---|---|---|---|---|---|")
    for class_name in TARGET_CLASSES:
        block = payload["per_class"][class_name]["f1"]
        paired = block["paired"]
        a(
            f"| {class_name} | {payload['per_class'][class_name]['support']} "
            f"| {_pm(block['baseline'])} | {_pm(block['candidate'])} "
            f"| {block['delta_points']:+.2f} | {_ratio(block['delta_over_pooled_std'])} "
            f"| {paired['candidate_wins']}/{paired['n']} |"
        )
    a("")

    # --- Per-class precision and recall -------------------------------------
    a("## 4. Precision and recall per class")
    a("")
    a(f"| Class | Metric | {label_a} | {label_b} | Δ |")
    a("|---|---|---|---|---|")
    for class_name in TARGET_CLASSES:
        for metric, metric_label in (("precision", "Precision"), ("recall", "Recall")):
            block = payload["per_class"][class_name][metric]
            a(
                f"| {class_name} | {metric_label} | {_pm(block['baseline'])} "
                f"| {_pm(block['candidate'])} | {block['delta_points']:+.2f} |"
            )
    a("")

    # --- Seed-by-seed differences --------------------------------------------
    a("## 5. Seed-by-seed differences")
    a("")
    a(
        "The two models were trained with the same seeds, but this does not "
        "make the runs paired: the starting weights differ by design, since "
        "they are the variable under study, and the two tokenizers split the "
        "training documents into different numbers of windows, so the batches "
        "differ as well. The per-seed differences still show whether a gap "
        "holds in every seed or depends on one of them, which the difference "
        "between the means alone does not show."
    )
    a("")

    macro_block = payload["global_metrics"]["f1_macro"]
    micro_block = payload["global_metrics"]["f1_micro"]
    a(f"| Seed | F1 macro {label_a} | F1 macro {label_b} | Δ macro | Δ micro |")
    a("|---|---|---|---|---|")
    for seed in sorted(macro_block["baseline"]["per_seed"].keys(), key=int):
        macro_a = macro_block["baseline"]["per_seed"][seed] * 100
        macro_b = macro_block["candidate"]["per_seed"][seed] * 100
        d_macro = macro_block["paired"]["per_seed_delta_points"].get(seed)
        d_micro = micro_block["paired"]["per_seed_delta_points"].get(seed)
        a(
            f"| {seed} | {macro_a:.2f} | {macro_b:.2f} "
            f"| {d_macro:+.2f} | {d_micro:+.2f} |"
        )
    a("")
    a(
        f"Mean Δ macro: **{macro_block['paired']['mean_points']:+.2f} ± "
        f"{macro_block['paired']['std_points']:.2f}** points "
        f"({macro_block['paired']['candidate_wins']}/{macro_block['paired']['n']} "
        f"seeds in favor of {label_b})."
    )
    a("")

    # --- Computational cost --------------------------------------------------
    a("## 6. Computational cost")
    a("")
    cost = payload["cost"]
    a(f"| Item | {label_a} | {label_b} |")
    a("|---|---|---|")
    t_a = cost["training_seconds"]["baseline"]
    t_b = cost["training_seconds"]["candidate"]
    a(
        f"| Training time per run (min) | {t_a['mean'] / 60:.1f} ± {t_a['std'] / 60:.1f} "
        f"| {t_b['mean'] / 60:.1f} ± {t_b['std'] / 60:.1f} |"
    )
    v_a = cost["vram_peak_mb"]["baseline"]
    v_b = cost["vram_peak_mb"]["candidate"]
    a(
        f"| VRAM peak (MB) | {v_a['mean']:.1f} ± {v_a['std']:.1f} "
        f"| {v_b['mean']:.1f} ± {v_b['std']:.1f} |"
    )
    a("")
    a(
        "The two models have the same architecture and the same vocabulary "
        "size: time and memory should be practically identical. A large gap "
        "would point to a difference in the number of chunks produced by the "
        "two tokenizers, and so to a comparison on different numbers of "
        "examples seen."
    )
    a("")

    # --- Selected representatives --------------------------------------------
    a("## 7. Representative selected for each model")
    a("")
    a("| Model | Seed | F1 macro dev | Checkpoint |")
    a("|---|---|---|---|")
    for role, label in (("baseline", label_a), ("candidate", label_b)):
        best = payload["best_seed"][role]
        a(
            f"| {label} | {best['seed']} | {best['f1_macro'] * 100:.2f} "
            f"| `{best['checkpoint_path']}` |"
        )
    a("")
    a(
        f"Selection criterion: `{payload['best_seed']['candidate']['criterion']}`. "
        f"{payload['best_seed']['candidate']['criterion_rationale']}"
    )
    a("")
    sanity = payload["sanity_check_summary"]
    a(
        f"Intrinsic sanity check passed by "
        f"{sanity['baseline']['passed_count']}/{sanity['baseline']['total_count']} runs of "
        f"{label_a} and by "
        f"{sanity['candidate']['passed_count']}/{sanity['candidate']['total_count']} runs of "
        f"{label_b}."
    )
    a("")

    # --- How to read these numbers -------------------------------------------
    a("## 8. How to read these numbers")
    a("")
    a(
        "1. **There is no significance test in this document.** "
        "The differences are reported without confidence intervals or "
        "p-values. A positive Δ does not allow saying that one model is "
        "better than the other."
    )
    a(
        "2. **The dev set is the set on which the best checkpoint of each "
        "run was selected.** The metrics reported here are therefore "
        "optimistically biased for both models. The unbiased evaluation is "
        "the test-set one, reported in `final_results.md`."
    )
    a(
        "3. **The dev set is small** (16 documents, with strong "
        "differences in style between the vendors that wrote them). "
        "Document sampling weighs on the metrics as much as the model does."
    )
    a(
        "4. **The spread across seeds is not uniform across classes.** Always "
        "compare the Δ of a class with its own σ, not with the Δ of another "
        "class: on high-spread classes a much larger difference is needed "
        "before it is even noticeable."
    )
    a(
        "5. **The 'seeds won' column is the most reliable reading of this "
        "table.** A difference between means driven by a single seed and a "
        "difference consistent across all seeds have the same Δ but a very "
        "different meaning."
    )
    a("")

    a("---")
    a("")
    a("To regenerate this document:")
    a("")
    a("```bash")
    a("python -m src.evaluation.compare_models \\")
    a(f"    --baseline {cmp_info['sources']['baseline']} \\")
    a(f"    --candidate {cmp_info['sources']['candidate']}")
    a("```")
    a("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Multi-seed aggregate of the reference model.",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="Multi-seed aggregate of the candidate model. "
        "Differences are oriented as candidate minus reference.",
    )
    parser.add_argument(
        "--label-baseline",
        default=None,
        help="Label of the reference model in the report. "
        "Default: the model_label stored in the aggregate.",
    )
    parser.add_argument(
        "--label-candidate",
        default=None,
        help="Label of the candidate model in the report. "
        "Default: the model_label stored in the aggregate.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=REPORTS_DIR / "dev_comparison.md",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=AGGREGATED_DIR / "dev_comparison.json",
    )
    args = parser.parse_args()

    agg_a = _load_aggregate(args.baseline)
    agg_b = _load_aggregate(args.candidate)

    # Default labels come from the aggregates, not from hand-typed names
    label_a = args.label_baseline or agg_a["aggregation"]["model_label"]
    label_b = args.label_candidate or agg_b["aggregation"]["model_label"]

    payload = build_payload(agg_a, agg_b, label_a, label_b, args.baseline, args.candidate)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    markdown = build_markdown(payload)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write(markdown)

    comparability = payload["comparability"]
    if not comparability["comparable"]:
        print("[WARNING] The two experiments are not fully comparable:")
        for key, ok in comparability["checks"].items():
            if not ok:
                print(f"  - {key}: DIVERGENT")
        print(
            "  The tables were generated anyway, but they compare "
            "two different experiments."
        )
    elif comparability["environment_differences"]:
        print(
            "[note] Differences in environment metadata only: "
            f"{list(comparability['environment_differences'].keys())}. "
            "Reported, with no effect on the metrics."
        )

    print(f"\n=== {label_b} vs {label_a} (dev set) ===")
    for level, metric, label in GLOBAL_METRICS[:2]:
        block = payload["global_metrics"][f"{metric}_{level}"]
        paired = block["paired"]
        print(
            f"  {label:<16} {block['baseline']['mean'] * 100:6.2f} -> "
            f"{block['candidate']['mean'] * 100:6.2f}  "
            f"(delta {block['delta_points']:+.2f}, "
            f"delta/sigma {_ratio(block['delta_over_pooled_std'])}, "
            f"seeds won {paired['candidate_wins']}/{paired['n']})"
        )
    print("\n  F1 per class:")
    for class_name in TARGET_CLASSES:
        block = payload["per_class"][class_name]["f1"]
        paired = block["paired"]
        print(
            f"    {class_name:<8} {block['baseline']['mean'] * 100:6.2f} -> "
            f"{block['candidate']['mean'] * 100:6.2f}  "
            f"(delta {block['delta_points']:+.2f}, "
            f"delta/sigma {_ratio(block['delta_over_pooled_std'])}, "
            f"seeds won {paired['candidate_wins']}/{paired['n']})"
        )

    print(f"\nReport saved to  {args.output_md}")
    print(f"Payload saved to {args.output_json}")


if __name__ == "__main__":
    main()