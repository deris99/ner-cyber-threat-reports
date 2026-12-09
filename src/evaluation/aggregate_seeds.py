"""Aggregate the dev metrics of runs that differ only in the random seed.

With 16 dev documents two seeds can differ by several F1 points, so each
model is reported as mean ± sample standard deviation (ddof=1) over its
seeds. The script reads the runs' `metrics.json`, checks that
hyperparameters and environment agree, summarizes every global and per-class
metric, and picks the best seed by dev macro-F1, which unlike micro-F1 does
not favor the frequent classes; that seed represents the model wherever a
single run is shown (confusion matrices, error analysis). Per-seed values
are kept in the output JSON.

Usage:
    python -m src.evaluation.aggregate_seeds \\
        --run-prefix roberta_seed \\
        --seeds 42 123 456 789 1024 \\
        --model-label roberta-base \\
        --output outputs/aggregated/roberta_dev.json
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data.loader import TARGET_CLASSES
from src.utils.paths import RUNS_DIR, as_project_relative, checkpoint_label

# Must be identical across runs, or the mean mixes different configurations
HP_KEYS_TO_CHECK: tuple[str, ...] = (
    "learning_rate",
    "batch_size_per_device",
    "gradient_accumulation_steps",
    "effective_batch_size",
    "num_epochs",
    "weight_decay",
    "warmup_ratio",
    "max_length",
    "stride",
)

# Library versions affect training numerically
ENV_KEYS_TO_CHECK: tuple[str, ...] = (
    "python_version",
    "torch_version",
    "transformers_version",
    "datasets_version",
    "seqeval_version",
    "cuda_version",
    "gpu_name",
)


def _summarize(values: list[float]) -> dict:
    """Summarize one metric over N runs: n, mean, sample std (ddof=1), min, max.

    The runs are a sample of possible runs, hence ddof=1. With a single run
    the sample std is undefined and is reported as 0.0.
    """
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    arr = np.array(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _load_run(run_dir: Path, seed: int) -> dict | None:
    """Load a run's `metrics.json`, or return None with a warning if missing.

    A missing run is skipped, so a partial aggregation is still possible.
    """
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        print(f"  [WARN] Run seed={seed}: {metrics_path} not found, skipped.")
        return None
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)


def _check_consistency(
    runs: list[dict],
    section: str,
    keys: tuple[str, ...],
) -> tuple[bool, dict, dict]:
    """Check that some keys of one section have the same value in every run.

    Returns:
        (consistent, shared_values, discrepancies): the values of the first
        run, and {key: {seed: value}} for keys where a run differs. A
        divergence is recorded in the payload, not raised.
    """
    if not runs:
        return True, {}, {}

    reference = runs[0].get(section, {})
    shared_values: dict = {}
    discrepancies: dict = {}

    for key in keys:
        ref_val = reference.get(key)
        shared_values[key] = ref_val
        for run in runs:
            run_val = run.get(section, {}).get(key)
            if run_val != ref_val:
                seed = run.get("run", {}).get("seed", "?")
                discrepancies.setdefault(key, {})[str(seed)] = run_val

    return (len(discrepancies) == 0, shared_values, discrepancies)


def _extract_scalar_metrics_per_seed(runs_by_seed: dict[int, dict]) -> dict:
    """Return {metric: {seed: value}} for the global dev metrics.

    `support` is left out: it depends only on the gold set and is the same
    for every seed.
    """
    metric_keys = [
        "precision",
        "recall",
        "f1",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]
    result: dict = {k: {} for k in metric_keys}

    for seed, run in runs_by_seed.items():
        dev = run["dev_metrics_document_level"]
        for k in metric_keys:
            result[k][seed] = dev[k]

    return result


def _extract_per_class_metrics_per_seed(runs_by_seed: dict[int, dict]) -> dict:
    """Return {class: {metric: {seed: value}}} for precision, recall and F1."""
    per_class: dict = {}
    for class_name in TARGET_CLASSES:
        per_class[class_name] = {
            "precision": {},
            "recall": {},
            "f1": {},
        }

    for seed, run in runs_by_seed.items():
        class_metrics = run["dev_metrics_document_level"]["per_class"]
        for class_name in TARGET_CLASSES:
            if class_name not in class_metrics:
                continue
            for metric_name in ("precision", "recall", "f1"):
                per_class[class_name][metric_name][seed] = class_metrics[
                    class_name
                ][metric_name]

    return per_class


def _select_best_seed(
    scalar_per_seed: dict,
) -> tuple[int, float]:
    """Pick the seed with the highest dev macro-F1; ties go to the lowest seed.

    The tie-break makes the choice independent of dict or file order.
    """
    f1_macro_by_seed: dict[int, float] = scalar_per_seed["f1_macro"]
    if not f1_macro_by_seed:
        raise ValueError(
            "No macro-F1 value available: cannot choose the best seed."
        )
    best_seed = min(
        f1_macro_by_seed.keys(),
        key=lambda s: (-f1_macro_by_seed[s], s),
    )
    return best_seed, f1_macro_by_seed[best_seed]


def _alternative_best_seeds(
    scalar_per_seed: dict,
    per_class_per_seed: dict,
) -> dict:
    """Return the best seed under other criteria (micro-F1, per-class F1).

    For discussion only; the representative stays the macro-F1 choice.
    """
    alternatives: dict = {}

    if scalar_per_seed["f1"]:
        best_seed = min(
            scalar_per_seed["f1"].keys(),
            key=lambda s: (-scalar_per_seed["f1"][s], s),
        )
        alternatives["by_f1_micro"] = {
            "seed": int(best_seed),
            "value": float(scalar_per_seed["f1"][best_seed]),
        }

    for class_name in TARGET_CLASSES:
        f1_by_seed = per_class_per_seed[class_name]["f1"]
        if not f1_by_seed:
            continue
        best_seed = min(
            f1_by_seed.keys(),
            key=lambda s: (-f1_by_seed[s], s),
        )
        alternatives[f"by_{class_name}_f1"] = {
            "seed": int(best_seed),
            "value": float(f1_by_seed[best_seed]),
        }

    return alternatives


def _support_and_paper_reference(runs_by_seed: dict[int, dict]) -> tuple[dict, dict]:
    """Return the gold support per class and the paper reference F1 values.

    The support explains the high variance on rare classes, where small count
    changes move the F1 a lot.
    """
    # Read from the first run and checked against the others
    first_run = next(iter(runs_by_seed.values()))
    first_per_class = first_run["dev_metrics_document_level"]["per_class"]
    supports: dict = {c: first_per_class[c]["support"] for c in TARGET_CLASSES}

    for seed, run in runs_by_seed.items():
        for c in TARGET_CLASSES:
            s = run["dev_metrics_document_level"]["per_class"][c]["support"]
            if s != supports[c]:
                print(
                    f"  [WARN] inconsistent support for class {c}: "
                    f"seed {seed} reports {s}, expected {supports[c]}."
                )

    paper_ref = first_run.get("sanity_check", {}).get(
        "reference_paper_test_set_f1", {}
    )
    return supports, paper_ref


def _mean_deltas_vs_paper_reference(
    per_class_per_seed: dict,
    paper_ref: dict,
) -> dict:
    """Return the mean per-class gap between our dev F1 and the paper's test F1.

    Informative only: the two values come from different sets.
    """
    deltas: dict = {}
    for class_name in TARGET_CLASSES:
        f1_by_seed = per_class_per_seed[class_name]["f1"]
        if not f1_by_seed or class_name not in paper_ref:
            continue
        run_values = [v * 100.0 for v in f1_by_seed.values()]
        ref_value = paper_ref[class_name]
        delta_values = [rv - ref_value for rv in run_values]
        deltas[class_name] = {
            "mean_delta": round(float(np.mean(delta_values)), 2),
            "std_delta": (
                round(float(np.std(delta_values, ddof=1)), 2)
                if len(delta_values) >= 2 else 0.0
            ),
            "paper_reference_f1_test_set": ref_value,
        }
    return deltas


def _print_summary_table(
    scalar_summary: dict,
    per_class_summary: dict,
    supports: dict,
    best_seed: int,
    best_f1_macro: float,
    best_checkpoint: str | None,
    sanity_summary: dict,
    n_runs: int,
    model_label: str,
    seeds: list[int],
) -> None:
    """Print a summary table of the aggregation."""
    print("\n" + "=" * 72)
    print(f" Multi-seed aggregation on the dev set, model: {model_label}")
    print(f" Seeds included: {seeds}  (N = {n_runs})")
    print("=" * 72)

    print(f"\n {'Metric':<20} {'mean':>8} {'std':>8} {'min':>8} {'max':>8}")
    print(" " + "-" * 60)
    for k, label in [
        ("f1", "F1 micro"),
        ("f1_macro", "F1 macro"),
        ("precision", "Precision micro"),
        ("recall", "Recall micro"),
    ]:
        s = scalar_summary[k]
        print(
            f" {label:<20} "
            f"{s['mean'] * 100:>7.2f} {s['std'] * 100:>7.2f} "
            f"{s['min'] * 100:>7.2f} {s['max'] * 100:>7.2f}"
        )

    print("\n Per class (entity-level F1, %):")
    print(
        f" {'Class':<10} {'support':>8} {'mean':>8} {'std':>8} "
        f"{'min':>8} {'max':>8}"
    )
    print(" " + "-" * 58)
    for class_name in TARGET_CLASSES:
        s = per_class_summary[class_name]["f1"]
        print(
            f" {class_name:<10} {supports[class_name]:>8d} "
            f"{s['mean'] * 100:>7.2f} {s['std'] * 100:>7.2f} "
            f"{s['min'] * 100:>7.2f} {s['max'] * 100:>7.2f}"
        )

    print()
    print(f" Best seed (criterion: dev F1 macro): seed={best_seed} "
          f"(F1 macro = {best_f1_macro * 100:.2f}%)")
    if best_checkpoint:
        print(f"   checkpoint: {best_checkpoint}")

    print(
        f"\n Intrinsic sanity check: "
        f"{sanity_summary['passed_count']}/{sanity_summary['total_count']} runs passed"
    )
    print("=" * 72)


def aggregate_seeds(
    run_prefix: str,
    seeds: list[int],
    model_label: str,
    output_path: Path,
    runs_dir: Path = RUNS_DIR,
) -> dict:
    """Build the multi-seed aggregate, save it and return it.

    Args:
        run_prefix: run folder prefix; "roberta_seed" reads roberta_seed42,
            roberta_seed123 and so on.
        model_label: model name stored in the payload (e.g. "roberta-base").
    """
    print(f"\nMulti-seed aggregation for {model_label} (prefix={run_prefix})")
    print(f"  requested seeds: {seeds}")

    runs_by_seed: dict[int, dict] = {}
    source_run_paths: dict[int, str] = {}
    for seed in seeds:
        run_dir = runs_dir / f"{run_prefix}{seed}"
        run_data = _load_run(run_dir, seed)
        if run_data is None:
            continue
        runs_by_seed[seed] = run_data
        source_run_paths[seed] = as_project_relative(run_dir)

    if not runs_by_seed:
        raise RuntimeError(
            f"No run could be loaded with prefix={run_prefix} and seeds={seeds}: "
            "check that training ran and the paths are right."
        )

    print(f"  runs loaded: {len(runs_by_seed)} / {len(seeds)}")

    if len(runs_by_seed) < 3:
        print(
            "  [WARNING] Fewer than 3 runs available: read the mean and "
            "standard deviation with great caution."
        )

    runs_list = list(runs_by_seed.values())

    # Divergences are recorded in the payload, not raised
    hp_consistent, hp_shared, hp_diffs = _check_consistency(
        runs_list, "hyperparameters", HP_KEYS_TO_CHECK
    )
    env_consistent, env_shared, env_diffs = _check_consistency(
        runs_list, "environment", ENV_KEYS_TO_CHECK
    )
    if not hp_consistent:
        print(f"  [WARN] Hyperparameters differ across runs: {list(hp_diffs.keys())}")
    if not env_consistent:
        print(f"  [WARN] Environment differs across runs: {list(env_diffs.keys())}")

    scalar_per_seed = _extract_scalar_metrics_per_seed(runs_by_seed)
    per_class_per_seed = _extract_per_class_metrics_per_seed(runs_by_seed)

    scalar_summary: dict = {}
    for metric_name, per_seed_values in scalar_per_seed.items():
        scalar_summary[metric_name] = {
            **_summarize(list(per_seed_values.values())),
            "per_seed": {str(s): float(v) for s, v in per_seed_values.items()},
        }

    per_class_summary: dict = {}
    for class_name in TARGET_CLASSES:
        per_class_summary[class_name] = {}
        for metric_name in ("precision", "recall", "f1"):
            per_seed_values = per_class_per_seed[class_name][metric_name]
            per_class_summary[class_name][metric_name] = {
                **_summarize(list(per_seed_values.values())),
                "per_seed": {str(s): float(v) for s, v in per_seed_values.items()},
            }

    supports, paper_ref = _support_and_paper_reference(runs_by_seed)
    mean_deltas_vs_paper = _mean_deltas_vs_paper_reference(
        per_class_per_seed, paper_ref
    )

    best_seed, best_f1_macro = _select_best_seed(scalar_per_seed)
    alt_bests = _alternative_best_seeds(scalar_per_seed, per_class_per_seed)
    best_checkpoint = runs_by_seed[best_seed].get("best_checkpoint_path")
    if best_checkpoint:
        best_checkpoint = checkpoint_label(best_checkpoint)

    # Training cost (time, VRAM), reported in the experimental setup
    training_seconds_by_seed: dict[int, float] = {}
    vram_peak_by_seed: dict[int, float] = {}
    for seed, run in runs_by_seed.items():
        dur = run.get("run", {}).get("duration_seconds_training")
        if dur is not None:
            training_seconds_by_seed[seed] = float(dur)
        vram = run.get("environment", {}).get("vram_peak_mb")
        if vram is not None:
            vram_peak_by_seed[seed] = float(vram)

    training_time_stats = {
        **_summarize(list(training_seconds_by_seed.values())),
        "per_seed": {str(s): v for s, v in training_seconds_by_seed.items()},
    }
    vram_peak_stats = {
        **_summarize(list(vram_peak_by_seed.values())),
        "per_seed": {str(s): v for s, v in vram_peak_by_seed.items()},
    }

    sanity_per_seed: dict[str, bool] = {}
    passed_count = 0
    for seed, run in runs_by_seed.items():
        passed = bool(run.get("sanity_check", {}).get("passed", False))
        sanity_per_seed[str(seed)] = passed
        if passed:
            passed_count += 1
    sanity_summary = {
        "passed_count": passed_count,
        "total_count": len(runs_by_seed),
        "per_seed_passed": sanity_per_seed,
    }

    payload: dict = {
        "aggregation": {
            "model_label": model_label,
            "run_prefix": run_prefix,
            "seeds_requested": seeds,
            "seeds_included": sorted(runs_by_seed.keys()),
            "n_runs": len(runs_by_seed),
            "aggregated_at": datetime.now().isoformat(),
            "source_run_paths": source_run_paths,
            "notes": (
                "Mean and standard deviation of the document-level dev metrics. "
                "Sample std (ddof=1). The best seed is selected by F1 "
                "macro (not micro) so as not to favor the most frequent classes; "
                "it is used as the model's representative in the test-set "
                "analyses. Per-seed values are kept in full, so derived "
                "statistics can be recomputed without rereading the individual "
                "metrics.json files."
            ),
        },
        "hyperparameters_consistency": {
            "consistent": hp_consistent,
            "shared_hyperparameters": hp_shared,
            "discrepancies": hp_diffs,
        },
        "environment_consistency": {
            "consistent": env_consistent,
            "shared_environment": env_shared,
            "discrepancies": env_diffs,
        },
        "aggregated_metrics_dev": {
            "micro": {
                "precision": scalar_summary["precision"],
                "recall": scalar_summary["recall"],
                "f1": scalar_summary["f1"],
            },
            "macro": {
                "precision": scalar_summary["precision_macro"],
                "recall": scalar_summary["recall_macro"],
                "f1": scalar_summary["f1_macro"],
            },
            "per_class": per_class_summary,
            "supports": supports,
        },
        "best_seed": {
            "criterion": "f1_macro_on_dev_document_level",
            "criterion_rationale": (
                "F1 macro (the arithmetic mean of the per-class F1 scores) "
                "weighs all four classes equally, while the micro average is "
                "dominated by the classes with the highest support (ORG and LOC "
                "in the dev set). "
                "With rare cyber classes the representative "
                "should be balanced."
            ),
            "seed": int(best_seed),
            "f1_macro": float(best_f1_macro),
            "checkpoint_path": best_checkpoint,
        },
        "alternative_best_seeds": alt_bests,
        "mean_deltas_vs_paper_reference": {
            "note": (
                "Mean gap on the dev set from the paper's reference "
                "(measured on the test set): an informative comparison, not a "
                "rigorous test. Test-set results are reported in "
                "final_results.md."
            ),
            "per_class": mean_deltas_vs_paper,
        },
        "training_time_stats": training_time_stats,
        "vram_peak_stats": vram_peak_stats,
        "sanity_check_summary": sanity_summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nAggregate saved to {output_path}")

    _print_summary_table(
        scalar_summary=scalar_summary,
        per_class_summary=per_class_summary,
        supports=supports,
        best_seed=best_seed,
        best_f1_macro=best_f1_macro,
        best_checkpoint=best_checkpoint,
        sanity_summary=sanity_summary,
        n_runs=len(runs_by_seed),
        model_label=model_label,
        seeds=sorted(runs_by_seed.keys()),
    )

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-prefix",
        required=True,
        help="Prefix of the run folder names. "
        "E.g. 'roberta_seed' reads outputs/runs/roberta_seed{seed}/ for each seed.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        required=True,
        help="Seeds to aggregate, separated by spaces.",
    )
    parser.add_argument(
        "--model-label",
        required=True,
        help="Model name (e.g. 'roberta-base'). "
        "Only identifies the group of runs in the payload.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path of the output JSON file.",
    )
    args = parser.parse_args()

    aggregate_seeds(
        run_prefix=args.run_prefix,
        seeds=args.seeds,
        model_label=args.model_label,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()