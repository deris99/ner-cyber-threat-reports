"""Continuation labels (I-) and the merge rule for adjacent fragments.

Recomputes from the saved predictions the report numbers that no other
script produces: the share of test words labeled `O` (Section 2.1); the I-
labels predicted by each run on dev and test, and the multi-word gold
entities recognized exactly (Section 10.4); test F1 after the merge rule,
which turns into `I-X` every `B-X` right after a word of class X (Section
10.4); the gap between the models in seqeval's non-strict default mode
(Section 12). The merge rule was defined after the test-set error analysis,
so its numbers measure the weight of a behavior, not a result of the
comparison.

Usage:
    python -m src.evaluation.continuation_labels
"""

import json
import statistics
from pathlib import Path

from seqeval.metrics import classification_report, f1_score
from seqeval.scheme import IOB2

from src.data.loader import TARGET_CLASSES
from src.evaluation.entities import extract_entities_strict
from src.utils.paths import PREDICTIONS_DIR, REPORTS_DIR, RUNS_DIR

SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1024)
MODELS: tuple[tuple[str, str], ...] = (
    ("roberta", "RoBERTa-base"),
    ("securebert", "SecureBERT"),
)
OUTPUT_TXT: Path = REPORTS_DIR / "diagnostics" / "continuation_labels.txt"


def _load(prefix: str, seed: int, split: str) -> list[dict]:
    if split == "test":
        path = PREDICTIONS_DIR / f"{prefix}_seed{seed}_test.json"
    else:
        path = RUNS_DIR / f"{prefix}_seed{seed}" / "predictions_dev.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def merge_adjacent(seq: list[str]) -> list[str]:
    """Turn into I-X every B-X that directly follows a word of class X."""
    out = list(seq)
    for i in range(1, len(out)):
        prev, cur = out[i - 1], out[i]
        if cur.startswith("B-") and prev != "O" and prev[2:] == cur[2:]:
            out[i] = "I-" + cur[2:]
    return out


def _strict_f1(gold: list[list[str]], pred: list[list[str]]) -> dict[str, float]:
    report = classification_report(
        gold, pred, mode="strict", scheme=IOB2, output_dict=True, zero_division=0
    )
    result = {"micro": report["micro avg"]["f1-score"] * 100}
    for c in TARGET_CLASSES:
        result[c] = report[c]["f1-score"] * 100 if c in report else 0.0
    return result


def _multiword_exact(gold: list[list[str]], pred: list[list[str]]) -> dict[str, tuple[int, int]]:
    """Return, per class, (multi-word gold entities matched exactly, total)."""
    hit = {c: 0 for c in TARGET_CLASSES}
    tot = {c: 0 for c in TARGET_CLASSES}
    for g, p in zip(gold, pred):
        predicted = set(extract_entities_strict(p))
        for ent in extract_entities_strict(g):
            label, start, end = ent
            if end > start:
                tot[label] += 1
                hit[label] += ent in predicted
    return {c: (hit[c], tot[c]) for c in TARGET_CLASSES}


def _ms(values: list[float]) -> str:
    return f"{statistics.mean(values):6.2f} ± {statistics.stdev(values):4.2f}"


def main() -> None:
    lines: list[str] = []
    out = lines.append

    test0 = _load("roberta", SEEDS[0], "test")
    n_words = sum(len(d["gold"]) for d in test0)
    n_o = sum(tag == "O" for d in test0 for tag in d["gold"])
    out(f"Test words with gold label O: {n_o}/{n_words} = {100 * n_o / n_words:.2f}%")
    out("")

    summary: dict[str, dict[str, list[float]]] = {}
    for prefix, label in MODELS:
        out(f"=== {label} ===")
        out("seed  split  " + "  ".join(f"I-{c:<7}" for c in TARGET_CLASSES)
            + "  | multi-word entities recognized exactly (test)")
        acc: dict[str, list[float]] = {}
        for seed in SEEDS:
            for split in ("dev", "test"):
                docs = _load(prefix, seed, split)
                gold = [d["gold"] for d in docs]
                pred = [d["predicted"] for d in docs]
                counts = {c: sum(t == f"I-{c}" for s in pred for t in s) for c in TARGET_CLASSES}
                row = f"{seed:<5} {split:<5}  " + "  ".join(f"{counts[c]:<9}" for c in TARGET_CLASSES)
                if split == "test":
                    mw = _multiword_exact(gold, pred)
                    row += "  | " + "  ".join(f"{c} {mw[c][0]}/{mw[c][1]}" for c in TARGET_CLASSES)
                    for key, val in _strict_f1(gold, pred).items():
                        acc.setdefault(key, []).append(val)
                    for key, val in _strict_f1(gold, [merge_adjacent(s) for s in pred]).items():
                        acc.setdefault(key + "_merged", []).append(val)
                    acc.setdefault("default_mode", []).append(f1_score(gold, pred) * 100)
                out(row)
        summary[prefix] = acc
        out("")
        out("Test F1, mean ± std over 5 seeds:          original         with merge rule")
        for key in ["micro"] + list(TARGET_CLASSES):
            out(f"  {key:<8}                              {_ms(acc[key])}   {_ms(acc[key + '_merged'])}")
        out(f"  micro-F1 with the seqeval default mode: {statistics.mean(acc['default_mode']):.2f}")
        out("")

    rb, sb = summary["roberta"], summary["securebert"]
    out("=== SecureBERT − RoBERTa differences (points, means over 5 seeds) ===")
    for key in ["micro"] + list(TARGET_CLASSES):
        d0 = statistics.mean(sb[key]) - statistics.mean(rb[key])
        d1 = statistics.mean(sb[key + "_merged"]) - statistics.mean(rb[key + "_merged"])
        out(f"  {key:<8} original {d0:+6.2f}   with merge rule {d1:+6.2f}")
    gap = statistics.mean(rb["default_mode"]) - statistics.mean(sb["default_mode"])
    out(f"  micro-F1 gap RoBERTa − SecureBERT, seqeval default mode: {gap:.2f}")

    text = "\n".join(lines)
    print(text)
    OUTPUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_TXT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
