"""Figures of the results and of the error analysis for the report.

Reads only the JSON files in outputs/aggregated/, the same source as the
reports, so it runs without dataset or checkpoints. Writes to reports/figures/:

    04_confusion_matrices.png   the two entity-level matrices side by side
    05_f1_per_class.png         per-class F1 of the three systems, with spread
    06_error_profile.png        error composition per system
    07_multitoken.png           outcome of one-word and multi-word entities

Usage:
    python -m src.evaluation.figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

# Non-interactive backend: files only, no display needed
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

from src.data.loader import TARGET_CLASSES
from src.utils.paths import AGGREGATED_DIR, REPORTS_DIR

# Model labels used as keys in the aggregated payloads
ROBERTA = "RoBERTa-base"
SECUREBERT = "SecureBERT"
BASELINE = "Baseline (spaCy + gazetteer)"

ERROR_CATEGORIES = ("type", "boundary", "missed", "spurious")

# Outcomes of a gold entity; 'spurious' applies to predictions only
OUTCOMES = ("correct", "type", "boundary", "missed")

# Each model keeps its color in every figure
COLOR_ROBERTA = "#2d6a9f"
COLOR_SECUREBERT = "#c4642a"
COLOR_BASELINE = "#8d8d8d"

# Green for correct, warmer tones for more severe errors
OUTCOME_COLORS = {
    "correct": "#4a8f5b",
    "type": "#e0b93c",
    "boundary": "#d9833b",
    "missed": "#b5484a",
    "spurious": "#7a4b7d",
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load(path: Path) -> dict:
    """Load a JSON file, naming the step that produces it if it is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The figures are built from the evaluation "
            "artifacts: run the modules that produce them first "
            "(confusion, final_results, error_analysis)."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# 04: entity-level confusion matrices
# --------------------------------------------------------------------------

def figure_confusion(out_path: Path) -> None:
    """Draw the two matrices side by side, predicted rows and gold columns.

    A power color scale (gamma < 1) keeps off-diagonal cells, often below ten
    against diagonals in the hundreds, distinguishable from zero; the counts
    are written in every cell. Both panels share the same scale.
    """
    data = {
        ROBERTA: _load(AGGREGATED_DIR / "confusion_roberta.json"),
        SECUREBERT: _load(AGGREGATED_DIR / "confusion_securebert.json"),
    }

    rows = list(TARGET_CLASSES) + ["missed"]
    cols = list(TARGET_CLASSES) + ["spurious"]

    # The margins here include boundary errors, unlike 'missed' and 'spurious'
    # in figure 06, so the axes use another name
    row_labels = list(TARGET_CLASSES) + ["unmatched"]
    col_labels = list(TARGET_CLASSES) + ["unmatched"]

    matrices = {}
    for label, payload in data.items():
        m = payload["confusion"]["matrix"]
        matrices[label] = np.array(
            [[m[r][c] for c in cols] for r in rows], dtype=float
        )

    vmax = max(mat.max() for mat in matrices.values())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (label, mat) in zip(axes, matrices.items()):
        ax.imshow(mat, cmap="Blues", norm=PowerNorm(gamma=0.45, vmin=0, vmax=vmax))

        ax.set_xticks(range(len(cols)), col_labels, rotation=35, ha="right")
        ax.set_yticks(range(len(rows)), row_labels)
        ax.set_xlabel("gold class")
        # On the second panel the label would overlap the first one's margin
        if ax is axes[0]:
            ax.set_ylabel("predicted class")
        ax.set_title(f"{label}  (seed {data[label]['seed']})")

        # White text on dark cells; the threshold is on the transformed scale
        threshold = PowerNorm(gamma=0.45, vmin=0, vmax=vmax).__call__(vmax) * 0.55
        norm = PowerNorm(gamma=0.45, vmin=0, vmax=vmax)
        for i in range(len(rows)):
            for j in range(len(cols)):
                value = int(mat[i, j])
                ax.text(
                    j,
                    i,
                    value if value else "·",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if norm(mat[i, j]) > threshold else "#222222",
                )

        # The margins hold missed and false positive entities, not class
        # confusions, so a line sets them apart
        ax.axhline(len(TARGET_CLASSES) - 0.5, color="white", linewidth=2)
        ax.axvline(len(TARGET_CLASSES) - 0.5, color="white", linewidth=2)

    fig.subplots_adjust(wspace=0.45)
    fig.suptitle(
        "Entity-level confusion matrix on the test set (exact boundaries)",
        y=1.02,
    )
    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------
# 05: per-class F1
# --------------------------------------------------------------------------

def figure_f1_per_class(out_path: Path) -> None:
    """Plot the per-class F1 of the three systems, with the seed spread as error bars.

    The baseline has no seeds, so its bar shows a single value, not zero
    variance. Classes where the bootstrap finds a significant difference
    between the two models (at 95%) are marked with an asterisk.
    """
    fr = _load(AGGREGATED_DIR / "final_results.json")

    systems = [
        (ROBERTA, COLOR_ROBERTA),
        (SECUREBERT, COLOR_SECUREBERT),
        ("Baseline", COLOR_BASELINE),
    ]

    x = np.arange(len(TARGET_CLASSES))
    width = 0.26

    fig, ax = plt.subplots(figsize=(8, 4.2))

    for i, (label, color) in enumerate(systems):
        offset = (i - 1) * width
        if label == "Baseline":
            means = [
                fr["baseline"]["per_class"][c]["f1"] * 100 for c in TARGET_CLASSES
            ]
            errors = None
        else:
            per_class = fr["models"][label]["per_class"]
            means = [per_class[c]["f1"]["mean"] * 100 for c in TARGET_CLASSES]
            errors = [per_class[c]["f1"]["std"] * 100 for c in TARGET_CLASSES]

        ax.bar(
            x + offset,
            means,
            width,
            label=label,
            color=color,
            yerr=errors,
            capsize=3,
            error_kw={"linewidth": 1, "ecolor": "#333333"},
        )

    # Asterisk above the classes where the bootstrap interval excludes zero
    per_metric = fr["significance"]["per_metric"]
    top = ax.get_ylim()[1]
    for j, class_name in enumerate(TARGET_CLASSES):
        if per_metric.get(class_name, {}).get("significant"):
            ax.text(x[j], top * 0.97, "∗", ha="center", va="top", fontsize=14)

    ax.set_xticks(x, TARGET_CLASSES)
    ax.set_ylabel("strict entity-level F1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title(
        "Per-class F1 on the test set: mean ± standard deviation over 5 seeds"
    )
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)

    significant = [
        c for c in TARGET_CLASSES if per_metric.get(c, {}).get("significant")
    ]
    note = (
        "∗ SecureBERT − RoBERTa difference significant at 95% (bootstrap)"
        if significant
        else "no per-class difference significant at 95%"
    )
    fig.text(0.5, -0.10, note, ha="center", fontsize=8, color="#444444")

    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------
# 06: error profile
# --------------------------------------------------------------------------

def figure_error_profile(out_path: Path) -> None:
    """Plot the composition of the errors of the two fine-tuned models.

    Systems with similar error counts can fail differently: RoBERTa produces
    more spurious and missed entities, SecureBERT more boundary errors. Bars
    use each model's best seed, like the confusion matrices;
    `error_breakdown.md` also gives the profile averaged over the 5 seeds.
    """
    payloads = {
        ROBERTA: _load(AGGREGATED_DIR / "confusion_roberta.json"),
        SECUREBERT: _load(AGGREGATED_DIR / "confusion_securebert.json"),
    }

    labels = [ROBERTA, SECUREBERT]
    values = {
        label: [payloads[label]["breakdown"]["pct_of_errors"][c] for c in ERROR_CATEGORIES]
        for label in labels
    }

    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(labels))
    left = np.zeros(len(labels))

    for k, category in enumerate(ERROR_CATEGORIES):
        widths = np.array([values[label][k] for label in labels])
        ax.barh(
            y,
            widths,
            left=left,
            color=OUTCOME_COLORS[category],
            label=category,
            height=0.55,
        )
        for i, (w, l) in enumerate(zip(widths, left)):
            if w >= 5:
                ax.text(
                    l + w / 2,
                    y[i],
                    f"{w:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                )
        left += widths

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of all errors (%)")
    ax.set_title("Error composition on the test set (best seed)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)

    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------
# 07: one-word and multi-word entities
# --------------------------------------------------------------------------

def figure_multitoken(out_path: Path) -> None:
    """Plot the outcome of gold entities split by number of words.

    On one-word entities the two models are close; on multi-word entities
    SecureBERT gets about one in five right against one in two for RoBERTa,
    mostly because it splits them into separate spans (Section 10.4 of the
    report). This accounts for much of the gap under the strict metric.
    """
    ea = _load(AGGREGATED_DIR / "error_analysis.json")

    bars = []
    for label in (ROBERTA, SECUREBERT):
        for bucket, bucket_label in (("single", "one word"), ("multi", "multiple words")):
            block = ea["multitoken"][label][bucket]
            bars.append(
                {
                    "label": f"{label}\n{bucket_label}",
                    "pct": block["pct"],
                    "total": block["total"],
                }
            )

    fig, ax = plt.subplots(figsize=(8, 4.0))
    x = np.arange(len(bars))
    bottom = np.zeros(len(bars))

    for outcome in OUTCOMES:
        heights = np.array([b["pct"].get(outcome, 0.0) for b in bars])
        ax.bar(
            x,
            heights,
            0.55,
            bottom=bottom,
            color=OUTCOME_COLORS[outcome],
            label=outcome,
        )
        for i, (h, bt) in enumerate(zip(heights, bottom)):
            if h >= 5:
                ax.text(
                    x[i],
                    bt + h / 2,
                    f"{h:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                )
        bottom += heights

    for i, b in enumerate(bars):
        ax.text(
            x[i], 101.5, f"n = {b['total']}", ha="center", va="bottom", fontsize=8,
            color="#444444",
        )

    ax.set_xticks(x, [b["label"] for b in bars])
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("share of gold entities (%)")
    ax.set_title("Outcome of gold entities by number of words (test set, best seed)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)

    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------

FIGURES = (
    ("04_confusion_matrices.png", figure_confusion),
    ("05_f1_per_class.png", figure_f1_per_class),
    ("06_error_profile.png", figure_error_profile),
    ("07_multitoken.png", figure_multitoken),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORTS_DIR / "figures",
        help="Output folder for the figures.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for filename, builder in FIGURES:
        out_path = args.output_dir / filename
        builder(out_path)
        print(f"  {filename}")

    print(f"\n{len(FIGURES)} figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()