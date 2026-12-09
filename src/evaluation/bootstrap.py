"""Bootstrap confidence intervals for the F1 difference between the two models.

The observed difference is SecureBERT minus RoBERTa-base, each averaged over
its 5 seeds on the full test set, for micro-F1 and per-class F1. The 95%
interval comes from the percentiles of 1000 document resamples; an interval
that contains zero means the difference is not significant.

- The document is the resampling unit: entities of the same report share
  style and vocabulary, so resampling entities would narrow the interval.
- Resampling is paired: each draw scores both models on the same documents.
- The 5 seeds are fixed in every draw. The interval therefore measures the
  uncertainty from sampling test documents, conditional on these runs; it
  does not cover seed variability, reported separately as the std across runs.

Reads outputs/predictions/ and first checks each seed's F1 from the internal
strict extractor against metrics_test.json.

Usage:
    python -m src.evaluation.bootstrap
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data.loader import TARGET_CLASSES
from src.evaluation.entities import (
    full_metrics_from_bio,
    metrics_from_document_indices,
    per_document_class_counts,
)
from src.utils.paths import AGGREGATED_DIR, PREDICTIONS_DIR, RUNS_DIR

DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1024)

# Differences are candidate − reference: positive means SecureBERT does better
REFERENCE = {"prefix": "roberta_seed", "label": "RoBERTa-base"}
CANDIDATE = {"prefix": "securebert_seed", "label": "SecureBERT"}

METRIC_KEYS: tuple[str, ...] = ("micro",) + tuple(TARGET_CLASSES)

# Allows for rounding in the stored values; a real mismatch between the two
# extractors would be orders of magnitude larger
CONSISTENCY_TOLERANCE = 1e-4


def _load_predictions(run_name: str) -> list[dict]:
    """Load the test predictions of one run from outputs/predictions/."""
    path = PREDICTIONS_DIR / f"{run_name}_test.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run "
            "'python -m src.evaluation.evaluate_test --all' first."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_group(prefix: str, seeds: list[int]) -> tuple[list, list, list[list[str]]]:
    """Load predictions and gold for all seeds of one model.

    Returns:
        (preds_by_seed, seeds_loaded, gold): BIO sequences per seed and
        document, the seeds found, and the gold sequences, which must be the
        same for every seed or the files do not refer to the same test set.
    """
    preds_by_seed: list[list[list[str]]] = []
    seeds_loaded: list[int] = []
    gold_reference: list[list[str]] | None = None

    for seed in seeds:
        run_name = f"{prefix}{seed}"
        try:
            data = _load_predictions(run_name)
        except FileNotFoundError as exc:
            print(f"  [WARN] {exc}")
            continue

        doc_gold = [d["gold"] for d in data]
        doc_pred = [d["predicted"] for d in data]

        if gold_reference is None:
            gold_reference = doc_gold
        elif doc_gold != gold_reference:
            raise RuntimeError(
                f"The gold of {run_name} differs from that of the other "
                "seeds: the prediction files do not refer to the same "
                "test set."
            )

        preds_by_seed.append(doc_pred)
        seeds_loaded.append(seed)

    if not preds_by_seed:
        raise RuntimeError(f"No predictions could be loaded for prefix '{prefix}'.")
    return preds_by_seed, seeds_loaded, gold_reference


def _consistency_check(prefix: str, seed: int, preds: list[list[str]], gold: list[list[str]]) -> None:
    """Check the F1 recomputed by the strict extractor against metrics_test.json."""
    metrics_path = RUNS_DIR / f"{prefix}{seed}" / "metrics_test.json"
    if not metrics_path.exists():
        print(f"  [note] {metrics_path.name} missing for seed {seed}: check skipped.")
        return
    with open(metrics_path, encoding="utf-8") as f:
        recorded = json.load(f)["test_metrics_document_level"]

    recomputed = full_metrics_from_bio(preds, gold)
    delta_micro = abs(recomputed["f1"] - recorded["f1"])
    max_delta = delta_micro
    for c in TARGET_CLASSES:
        max_delta = max(
            max_delta,
            abs(recomputed["per_class"][c]["f1"] - recorded["per_class"][c]["f1"]),
        )
    if max_delta > CONSISTENCY_TOLERANCE:
        raise RuntimeError(
            f"[{prefix}{seed}] recomputed F1 differs from the recorded one "
            f"(max delta {max_delta:.6f}). The strict extractor does not match "
            "seqeval: the bootstrap cannot be trusted until this is resolved."
        )


def _mean_over_seeds(
    counts_by_seed: list[list],
    indices: list[int] | range,
) -> dict[str, float]:
    """Average a model's metrics over its seeds on a set of documents."""
    per_seed = [metrics_from_document_indices(c, indices) for c in counts_by_seed]
    return {
        key: float(np.mean([s[key] for s in per_seed])) for key in METRIC_KEYS
    }


def run_bootstrap(
    seeds: list[int],
    n_boot: int,
    ci: float,
    rng_seed: int,
) -> dict:
    """Run the whole bootstrap and return the results payload."""
    print(f"Loading predictions: {CANDIDATE['label']} vs {REFERENCE['label']}")
    ref_preds, ref_seeds, gold = _load_group(REFERENCE["prefix"], seeds)
    cand_preds, cand_seeds, cand_gold = _load_group(CANDIDATE["prefix"], seeds)

    if gold != cand_gold:
        raise RuntimeError(
            "The two models have different gold sequences: test sets not aligned."
        )
    n_docs = len(gold)
    print(f"  test documents   : {n_docs}")
    print(f"  reference seeds  : {ref_seeds}")
    print(f"  candidate seeds  : {cand_seeds}")

    print("\nConsistency check against the recorded metrics...")
    for seed, preds in zip(ref_seeds, ref_preds):
        _consistency_check(REFERENCE["prefix"], seed, preds, gold)
    for seed, preds in zip(cand_seeds, cand_preds):
        _consistency_check(CANDIDATE["prefix"], seed, preds, gold)
    print("  OK: recomputed F1 scores match the recorded ones.")

    ref_counts = [per_document_class_counts(p, gold) for p in ref_preds]
    cand_counts = [per_document_class_counts(p, gold) for p in cand_preds]

    all_indices = range(n_docs)
    ref_full = _mean_over_seeds(ref_counts, all_indices)
    cand_full = _mean_over_seeds(cand_counts, all_indices)
    observed_diff = {k: cand_full[k] - ref_full[k] for k in METRIC_KEYS}

    # Paired bootstrap: the same indices score both models
    print(f"\nBootstrap: {n_boot} resamples, CI {int(ci * 100)}%, rng_seed={rng_seed}")
    rng = np.random.default_rng(rng_seed)
    boot_diffs: dict[str, list[float]] = {k: [] for k in METRIC_KEYS}
    for _ in range(n_boot):
        idx = rng.integers(0, n_docs, size=n_docs).tolist()
        ref_b = _mean_over_seeds(ref_counts, idx)
        cand_b = _mean_over_seeds(cand_counts, idx)
        for k in METRIC_KEYS:
            boot_diffs[k].append(cand_b[k] - ref_b[k])

    lower_pct = (1 - ci) / 2 * 100
    upper_pct = (1 + ci) / 2 * 100

    results: dict[str, dict] = {}
    for k in METRIC_KEYS:
        arr = np.array(boot_diffs[k]) * 100.0  # Percentage points
        low, high = np.percentile(arr, [lower_pct, upper_pct])
        significant = not (low <= 0.0 <= high)
        results[k] = {
            "reference_mean_f1": round(ref_full[k] * 100, 2),
            "candidate_mean_f1": round(cand_full[k] * 100, 2),
            "observed_diff_points": round(observed_diff[k] * 100, 2),
            "ci_low_points": round(float(low), 2),
            "ci_high_points": round(float(high), 2),
            "significant_at_ci": bool(significant),
            "boot_mean_diff_points": round(float(arr.mean()), 2),
        }

    payload = {
        "meta": {
            "reference_model": REFERENCE["label"],
            "candidate_model": CANDIDATE["label"],
            "difference_orientation": "candidate − reference (SecureBERT − RoBERTa)",
            "n_documents": n_docs,
            "n_bootstrap": n_boot,
            "confidence_level": ci,
            "rng_seed": rng_seed,
            "reference_seeds": ref_seeds,
            "candidate_seeds": cand_seeds,
            "created_at": datetime.now().isoformat(),
            "method": (
                "Paired bootstrap at document level. On each resample the F1 of "
                "a model is the mean of the F1 of its seeds on those documents; "
                "the difference is candidate − reference. The 95% interval is "
                "read from the 2.5 and 97.5 percentiles of the distribution of "
                "the differences. 'significant_at_ci' is true only if zero lies "
                "outside the interval."
            ),
        },
        "results": results,
    }
    return payload


def _print_summary(payload: dict) -> None:
    r = payload["results"]
    meta = payload["meta"]
    print("\n" + "=" * 76)
    print(f" Bootstrap CI {int(meta['confidence_level'] * 100)}%  "
          f"({meta['candidate_model']} − {meta['reference_model']})")
    print("=" * 76)
    print(f" {'metric':<10} {'RoBERTa':>9} {'SecureB':>9} {'Δ pts':>8} "
          f"{'CI95':>18} {'signif.':>9}")
    print(" " + "-" * 70)
    order = ["micro"] + list(TARGET_CLASSES)
    label = {"micro": "micro-F1"}
    for k in order:
        b = r[k]
        ci_str = f"[{b['ci_low_points']:+.2f}, {b['ci_high_points']:+.2f}]"
        print(
            f" {label.get(k, k):<10} {b['reference_mean_f1']:>9.2f} "
            f"{b['candidate_mean_f1']:>9.2f} {b['observed_diff_points']:>+8.2f} "
            f"{ci_str:>18} {'yes' if b['significant_at_ci'] else 'no':>9}"
        )
    print("=" * 76)
    print(" 'yes' = zero lies outside the interval: significant difference.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--rng-seed", type=int, default=12345)
    parser.add_argument(
        "--output",
        type=Path,
        default=AGGREGATED_DIR / "bootstrap_test.json",
    )
    args = parser.parse_args()

    payload = run_bootstrap(
        seeds=args.seeds,
        n_boot=args.n_boot,
        ci=args.ci,
        rng_seed=args.rng_seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    _print_summary(payload)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()