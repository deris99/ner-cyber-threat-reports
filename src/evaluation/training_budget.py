"""Comparison of two training budgets: 8 epochs (main runs) and 16 epochs.

The main runs train both models for 8 epochs, a budget chosen on the dev set
with RoBERTa-base alone. With that budget SecureBERT stays close to zero dev
macro-F1 for the first three epochs and never predicts I-MALWARE and I-GROUP,
signs that it converges more slowly. The runs <model>_seed<seed>_e16 repeat
the main ones with 16 epochs and nothing else changed: same code,
hyperparameters, seeds and checkpoint selection on the dev set.

The 16-epoch runs were trained after the error analysis on the test set.
Their test evaluation was decided before looking at their dev results, and
it is a second evaluation, reported next to the main one, which stays as it
is.

For both budgets the script reports:
- dev: document-level F1 (micro, macro, per class), mean ± std over the
  seeds; the epoch of the selected checkpoint; the I- labels predicted;
- test, once outputs/predictions/<run>_test.json exists for every run: the
  same metrics; the multi-word gold entities recognized exactly; the paired
  bootstrap 95% interval of three differences (SecureBERT − RoBERTa at 16
  epochs, and 16 − 8 epochs for each model); the F1 after the merge rule of
  continuation_labels.py;
- the dev macro-F1 per epoch, as a figure.

Before reporting, it checks that the 8-epoch numbers it recomputes match the
official outputs: the dev aggregates, the test metrics of every run, and the
interval in bootstrap_test.json. Test F1 is recomputed with the strict
extractor of entities.py, which the same check ties to seqeval.

Outputs:
    outputs/aggregated/training_budget.json
    reports/diagnostics/training_budget.txt
    reports/figures/08_training_budget.png

Usage:
    python -m src.evaluation.training_budget
"""

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data.loader import TARGET_CLASSES
from src.evaluation.continuation_labels import merge_adjacent
from src.evaluation.entities import (
    extract_entities_strict,
    full_metrics_from_bio,
    metrics_from_document_indices,
    per_document_class_counts,
)
from src.evaluation.figures import COLOR_ROBERTA, COLOR_SECUREBERT, plt
from src.utils.paths import AGGREGATED_DIR, PREDICTIONS_DIR, REPORTS_DIR, RUNS_DIR

SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1024)
MODELS: tuple[tuple[str, str], ...] = (
    ("roberta", "RoBERTa-base"),
    ("securebert", "SecureBERT"),
)
# Budget label and suffix of the run folder names
BUDGETS: tuple[tuple[str, str], ...] = (("8", ""), ("16", "_e16"))

METRICS: tuple[str, ...] = ("micro", "macro") + tuple(TARGET_CLASSES)
BOOT_KEYS: tuple[str, ...] = ("micro",) + tuple(TARGET_CLASSES)

# Same settings as bootstrap.py, so that the 8-epoch interval can be checked
N_BOOT = 1000
CI = 0.95
RNG_SEED = 12345
TOLERANCE = 1e-4

OUTPUT_JSON: Path = AGGREGATED_DIR / "training_budget.json"
OUTPUT_TXT: Path = REPORTS_DIR / "diagnostics" / "training_budget.txt"
OUTPUT_FIG: Path = REPORTS_DIR / "figures" / "08_training_budget.png"


def _run_name(prefix: str, seed: int, suffix: str) -> str:
    return f"{prefix}_seed{seed}{suffix}"


def _load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _mean_std(values: list[float]) -> dict:
    """Mean and sample std (ddof=1), as in aggregate_seeds.py."""
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "per_seed": values,
    }


def _metric_row(metrics: dict) -> dict[str, float]:
    """Micro, macro and per-class F1 in points from a metrics block."""
    row = {"micro": metrics["f1"] * 100, "macro": metrics["f1_macro"] * 100}
    for c in TARGET_CLASSES:
        row[c] = metrics["per_class"][c]["f1"] * 100
    return row


def _count_continuation(docs: list[dict], key: str = "predicted") -> dict[str, int]:
    return {
        c: sum(tag == f"I-{c}" for d in docs for tag in d[key]) for c in TARGET_CLASSES
    }


def _multiword_exact(gold: list[list[str]], pred: list[list[str]]) -> dict[str, list[int]]:
    """Per class: [multi-word gold entities matched exactly, total]."""
    hit = {c: 0 for c in TARGET_CLASSES}
    tot = {c: 0 for c in TARGET_CLASSES}
    for g, p in zip(gold, pred):
        predicted = set(extract_entities_strict(p))
        for ent in extract_entities_strict(g):
            label, start, end = ent
            if end > start:
                tot[label] += 1
                hit[label] += ent in predicted
    return {c: [hit[c], tot[c]] for c in TARGET_CLASSES}


# --------------------------------------------------------------------- dev


def dev_summary(prefix: str, suffix: str) -> dict:
    """Dev results of the 5 runs of one model with one budget."""
    per_seed: dict[int, dict] = {}
    curves: dict[int, list[float]] = {}
    gold_continuation = None

    for seed in SEEDS:
        name = _run_name(prefix, seed, suffix)
        metrics = _load_json(RUNS_DIR / name / "metrics.json")
        preds = _load_json(RUNS_DIR / name / "predictions_dev.json")

        evals = [e for e in metrics["epoch_log"] if "eval_loss" in e]
        epoch_by_step = {e["step"]: e["epoch"] for e in evals}
        best_step = int(Path(metrics["best_checkpoint_path"]).name.split("-")[-1])

        per_seed[seed] = {
            **_metric_row(metrics["dev_metrics_document_level"]),
            "num_epochs": metrics["hyperparameters"]["num_epochs"],
            "best_epoch": epoch_by_step.get(best_step),
            "continuation_labels": _count_continuation(preds),
        }
        curves[seed] = [e["eval_f1_macro"] * 100 for e in evals]
        if gold_continuation is None:
            gold_continuation = _count_continuation(preds, key="gold")

    return {
        "per_seed": per_seed,
        "summary": {k: _mean_std([per_seed[s][k] for s in SEEDS]) for k in METRICS},
        "macro_per_epoch_chunk_level": curves,
        "gold_continuation_labels": gold_continuation,
    }


# -------------------------------------------------------------------- test


def _test_available(suffix: str) -> bool:
    return all(
        (PREDICTIONS_DIR / f"{_run_name(p, s, suffix)}_test.json").exists()
        for p, _ in MODELS
        for s in SEEDS
    )


def test_summary(prefix: str, suffix: str) -> tuple[dict, list[list[list[str]]], list[list[str]]]:
    """Test results of the 5 runs of one model with one budget.

    Also returns the predictions per seed and the gold, for the bootstrap.
    """
    per_seed: dict[int, dict] = {}
    preds_by_seed: list[list[list[str]]] = []
    gold_ref: list[list[str]] | None = None

    for seed in SEEDS:
        name = _run_name(prefix, seed, suffix)
        docs = _load_json(PREDICTIONS_DIR / f"{name}_test.json")
        recorded = _load_json(RUNS_DIR / name / "metrics_test.json")["test_metrics_document_level"]
        gold = [d["gold"] for d in docs]
        pred = [d["predicted"] for d in docs]

        if gold_ref is None:
            gold_ref = gold
        elif gold != gold_ref:
            raise RuntimeError(f"The gold of {name} differs from the other runs.")

        # The strict extractor must give the seqeval values stored in metrics_test.json
        recomputed = full_metrics_from_bio(pred, gold)
        delta = max(
            [abs(recomputed["f1"] - recorded["f1"])]
            + [abs(recomputed["per_class"][c]["f1"] - recorded["per_class"][c]["f1"])
               for c in TARGET_CLASSES]
        )
        if delta > TOLERANCE:
            raise RuntimeError(
                f"[{name}] recomputed test F1 differs from metrics_test.json "
                f"(max delta {delta:.6f})."
            )

        merged = full_metrics_from_bio([merge_adjacent(p) for p in pred], gold)
        per_seed[seed] = {
            **_metric_row(recorded),
            "continuation_labels": _count_continuation(docs),
            "multiword_exact": _multiword_exact(gold, pred),
            "merge_rule": _metric_row(merged),
        }
        preds_by_seed.append(pred)

    summary = {k: _mean_std([per_seed[s][k] for s in SEEDS]) for k in METRICS}
    summary_merge = {
        k: _mean_std([per_seed[s]["merge_rule"][k] for s in SEEDS]) for k in METRICS
    }
    return (
        {"per_seed": per_seed, "summary": summary, "summary_merge_rule": summary_merge},
        preds_by_seed,
        gold_ref,
    )


def paired_bootstrap(
    ref_preds: list[list[list[str]]],
    cand_preds: list[list[list[str]]],
    gold: list[list[str]],
) -> dict:
    """Paired document-level bootstrap of candidate − reference (as bootstrap.py).

    On each resample the F1 of a group is the mean of the F1 of its seeds on
    the drawn documents. Each call starts its own generator with RNG_SEED,
    so every comparison is reproducible on its own.
    """
    ref_counts = [per_document_class_counts(p, gold) for p in ref_preds]
    cand_counts = [per_document_class_counts(p, gold) for p in cand_preds]
    n_docs = len(gold)

    def mean_over_seeds(counts_by_seed, indices):
        per_seed = [metrics_from_document_indices(c, indices) for c in counts_by_seed]
        return {k: float(np.mean([s[k] for s in per_seed])) for k in BOOT_KEYS}

    ref_full = mean_over_seeds(ref_counts, range(n_docs))
    cand_full = mean_over_seeds(cand_counts, range(n_docs))

    rng = np.random.default_rng(RNG_SEED)
    diffs: dict[str, list[float]] = {k: [] for k in BOOT_KEYS}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n_docs, size=n_docs).tolist()
        ref_b = mean_over_seeds(ref_counts, idx)
        cand_b = mean_over_seeds(cand_counts, idx)
        for k in BOOT_KEYS:
            diffs[k].append(cand_b[k] - ref_b[k])

    lower, upper = (1 - CI) / 2 * 100, (1 + CI) / 2 * 100
    results = {}
    for k in BOOT_KEYS:
        arr = np.array(diffs[k]) * 100.0
        low, high = np.percentile(arr, [lower, upper])
        results[k] = {
            "reference_mean_f1": round(ref_full[k] * 100, 2),
            "candidate_mean_f1": round(cand_full[k] * 100, 2),
            "observed_diff_points": round((cand_full[k] - ref_full[k]) * 100, 2),
            "ci_low_points": round(float(low), 2),
            "ci_high_points": round(float(high), 2),
            "significant_at_ci": bool(not (low <= 0.0 <= high)),
        }
    return results


# ------------------------------------------------------------- self-checks


def check_dev_aggregates(dev: dict) -> str:
    """The 8-epoch dev means must match roberta_dev.json and securebert_dev.json."""
    for prefix, _ in MODELS:
        official = _load_json(AGGREGATED_DIR / f"{prefix}_dev.json")["aggregated_metrics_dev"]
        expected = {
            "micro": official["micro"]["f1"]["mean"],
            "macro": official["macro"]["f1"]["mean"],
            **{c: official["per_class"][c]["f1"]["mean"] for c in TARGET_CLASSES},
        }
        for k, value in expected.items():
            got = dev[prefix]["8"]["summary"][k]["mean"]
            if abs(got - value * 100) > TOLERANCE:
                raise RuntimeError(
                    f"Dev {prefix} {k}: recomputed {got:.4f}, official {value * 100:.4f}."
                )
    return "8-epoch dev means match roberta_dev.json and securebert_dev.json: OK"


def check_bootstrap(results_8: dict) -> str:
    """The 8-epoch bootstrap must reproduce bootstrap_test.json exactly."""
    official = _load_json(AGGREGATED_DIR / "bootstrap_test.json")["results"]
    fields = ("observed_diff_points", "ci_low_points", "ci_high_points", "significant_at_ci")
    for k in BOOT_KEYS:
        for f in fields:
            if results_8[k][f] != official[k][f]:
                raise RuntimeError(
                    f"Bootstrap 8 epochs, {k}.{f}: {results_8[k][f]} here, "
                    f"{official[k][f]} in bootstrap_test.json."
                )
    return "8-epoch bootstrap reproduces bootstrap_test.json: OK"


# ------------------------------------------------------------------ figure


def plot_curves(dev: dict, out_path: Path) -> None:
    """Dev macro-F1 per epoch, mean ± std over the seeds, for each model and budget."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    colors = {"roberta": COLOR_ROBERTA, "securebert": COLOR_SECUREBERT}
    styles = {"8": "--", "16": "-"}

    end_values: dict[str, float] = {}
    for prefix, label in MODELS:
        for budget, _ in BUDGETS:
            curves = dev[prefix][budget]["macro_per_epoch_chunk_level"]
            arr = np.array([curves[s] for s in SEEDS])
            mean, std = arr.mean(axis=0), arr.std(axis=0, ddof=1)
            epochs = np.arange(1, arr.shape[1] + 1)
            ax.plot(epochs, mean, styles[budget], color=colors[prefix], linewidth=2,
                    label=f"{label}, {budget} epochs")
            ax.fill_between(epochs, mean - std, mean + std, color=colors[prefix],
                            alpha=0.12, linewidth=0)
            if budget == "16":
                end_values[label] = float(mean[-1])

    # Direct labels at the end of the 16-epoch curves, kept apart if close;
    # the legend identifies all four curves
    labels = sorted(end_values, key=end_values.get)
    y = [end_values[l] for l in labels]
    if len(y) == 2 and y[1] - y[0] < 3:
        mid = (y[0] + y[1]) / 2
        y = [mid - 1.5, mid + 1.5]
    for label, y_text in zip(labels, y):
        ax.annotate(label, (16, end_values[label]), xytext=(16.3, y_text),
                    textcoords="data", va="center", fontsize=7.5, color="#333333")

    ax.set_xlabel("epoch")
    ax.set_ylabel("dev macro-F1 (chunk level)")
    ax.set_xticks(range(1, 17))
    ax.set_xlim(0.5, 19.5)
    ax.set_ylim(0, 85)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    ax.set_title("Dev macro-F1 during training, mean ± std over 5 seeds")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# ------------------------------------------------------------------ report


def _ms(stat: dict) -> str:
    return f"{stat['mean']:6.2f} ± {stat['std']:4.2f}"


def _table(lines: list[str], block: dict, key: str = "summary") -> None:
    lines.append(f"{'model':<13} {'budget':<7} " + " ".join(f"{m:>14}" for m in METRICS))
    for prefix, label in MODELS:
        for budget, _ in BUDGETS:
            s = block[prefix][budget][key]
            lines.append(f"{label:<13} {budget + ' ep':<7} "
                         + " ".join(f"{_ms(s[m]):>14}" for m in METRICS))


def build_report(payload: dict) -> list[str]:
    out: list[str] = []
    dev, test = payload["dev"], payload["test"]
    out.append("Training budget: 8 epochs (main runs) vs 16 epochs (runs *_e16)")
    out.append(f"Seeds {' '.join(map(str, SEEDS))}. Same code, hyperparameters and "
               "checkpoint selection on dev: only the number of epochs changes.")
    out.append("")

    out.append("=== DEV, document level, F1 mean ± std over 5 seeds ===")
    _table(out, dev)
    out.append("")
    for budget, _ in BUDGETS:
        wins = sum(dev["securebert"][budget]["per_seed"][s]["micro"]
                   > dev["roberta"][budget]["per_seed"][s]["micro"] for s in SEEDS)
        out.append(f"Seeds where SecureBERT > RoBERTa on dev micro-F1, {budget} epochs: {wins}/5")
    out.append("")
    out.append("Epoch of the checkpoint selected on dev, per seed:")
    for prefix, label in MODELS:
        for budget, _ in BUDGETS:
            ep = [dev[prefix][budget]["per_seed"][s]["best_epoch"] for s in SEEDS]
            out.append(f"  {label:<13} {budget:>2} ep: " + " ".join(f"{int(e):>2}" for e in ep))
    out.append("")
    gold = dev["roberta"]["8"]["gold_continuation_labels"]
    out.append("I- labels predicted on dev (gold: "
               + ", ".join(f"I-{c} {gold[c]}" for c in TARGET_CLASSES) + ")")
    out.append(f"  {'model':<13} {'budget':<7} {'seed':<5} "
               + " ".join(f"{'I-' + c:>10}" for c in TARGET_CLASSES))
    for prefix, label in MODELS:
        for budget, _ in BUDGETS:
            for s in SEEDS:
                cl = dev[prefix][budget]["per_seed"][s]["continuation_labels"]
                out.append(f"  {label:<13} {budget + ' ep':<7} {s:<5} "
                           + " ".join(f"{cl[c]:>10}" for c in TARGET_CLASSES))
    out.append("")

    out.append("=== TEST ===")
    if test is None:
        out.append("Not available yet: the 16-epoch runs have no test predictions. Run")
        out.append("    python -m src.evaluation.evaluate_test --run outputs/runs/<run>")
        out.append("for each *_e16 run, then this script again.")
    else:
        out.append("F1 mean ± std over 5 seeds (document level):")
        _table(out, test)
        out.append("")
        out.append(f"Paired bootstrap, {N_BOOT} document resamples, {int(CI * 100)}% CI, "
                   "differences in points (candidate − reference):")
        out.append(f"  {'comparison':<34} {'metric':<8} {'ref':>7} {'cand':>7} "
                   f"{'diff':>7} {'CI':>18} {'signif':>7}")
        for comp_name, comp in payload["bootstrap_test"].items():
            for k in BOOT_KEYS:
                r = comp[k]
                ci = f"[{r['ci_low_points']:+.2f}, {r['ci_high_points']:+.2f}]"
                out.append(f"  {comp_name:<34} {k:<8} {r['reference_mean_f1']:>7.2f} "
                           f"{r['candidate_mean_f1']:>7.2f} {r['observed_diff_points']:>+7.2f} "
                           f"{ci:>18} {'yes' if r['significant_at_ci'] else 'no':>7}")
            out.append("")
        out.append("Multi-word gold entities recognized exactly, and I- labels predicted (test):")
        for prefix, label in MODELS:
            for budget, _ in BUDGETS:
                for s in SEEDS:
                    ps = test[prefix][budget]["per_seed"][s]
                    mw = "  ".join(f"{c} {ps['multiword_exact'][c][0]}/{ps['multiword_exact'][c][1]}"
                                   for c in TARGET_CLASSES)
                    cl = " ".join(f"I-{c} {ps['continuation_labels'][c]}" for c in TARGET_CLASSES)
                    out.append(f"  {label:<13} {budget + ' ep':<6} {s:<5} {mw}   | {cl}")
        out.append("")
        out.append("Merge rule of continuation_labels.py (diagnostic), test F1 mean ± std:")
        _table(out, test, key="summary_merge_rule")
    out.append("")

    out.append("=== Checks ===")
    for line in payload["checks"]:
        out.append(f"  {line}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()

    dev = {p: {b: dev_summary(p, suf) for b, suf in BUDGETS} for p, _ in MODELS}
    checks = [check_dev_aggregates(dev)]

    test = None
    boot = None
    groups: dict[tuple[str, str], list] = {}
    gold = None
    for prefix, _ in MODELS:
        _, preds, gold = test_summary(prefix, "")
        groups[(prefix, "8")] = preds
    checks.append("recomputed test F1 matches metrics_test.json, 8-epoch runs: OK")
    checks.append(check_bootstrap(
        paired_bootstrap(groups[("roberta", "8")], groups[("securebert", "8")], gold)))

    if _test_available("_e16"):
        test = {p: {} for p, _ in MODELS}
        for prefix, _ in MODELS:
            for budget, suffix in BUDGETS:
                summary, preds, gold = test_summary(prefix, suffix)
                test[prefix][budget] = summary
                groups[(prefix, budget)] = preds
        checks.append("recomputed test F1 matches metrics_test.json, 16-epoch runs: OK")
        boot = {
            "SecureBERT − RoBERTa, 16 epochs": paired_bootstrap(
                groups[("roberta", "16")], groups[("securebert", "16")], gold),
            "RoBERTa, 16 − 8 epochs": paired_bootstrap(
                groups[("roberta", "8")], groups[("roberta", "16")], gold),
            "SecureBERT, 16 − 8 epochs": paired_bootstrap(
                groups[("securebert", "8")], groups[("securebert", "16")], gold),
        }

    payload = {
        "meta": {
            "created_at": datetime.now().isoformat(),
            "seeds": list(SEEDS),
            "budgets": {b: f"run folders <model>_seed<seed>{suf}" for b, suf in BUDGETS},
            "n_bootstrap": N_BOOT,
            "confidence_level": CI,
            "rng_seed": RNG_SEED,
            "note": (
                "The 16-epoch runs were trained after the error analysis on the "
                "test set; their test evaluation was decided before looking at "
                "their dev results and is a second evaluation, next to the main "
                "8-epoch one."
            ),
        },
        "dev": dev,
        "test": test,
        "bootstrap_test": boot,
        "checks": checks,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    lines = build_report(payload)
    OUTPUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    plot_curves(dev, OUTPUT_FIG)

    print("\n".join(lines))
    print(f"\nSaved {OUTPUT_JSON}\n      {OUTPUT_TXT}\n      {OUTPUT_FIG}")


if __name__ == "__main__":
    main()
