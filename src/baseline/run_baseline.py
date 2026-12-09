"""Evaluate the non-transformer baseline on dev and test.

Writes `outputs/runs/baseline_spacy_gaz/metrics.json`, the word-level
predictions `predictions_<split>.json` in the same format as the fine-tuned
models (plus `predicted_spans`, the source of each span), and
`reports/baseline_metrics.md`, rendered from the same payload.

The baseline is also evaluated on the frozen test set because nothing in it
can be tuned on the test: no learned parameters, checkpoints or thresholds.
Its design choices (label mapping, conflict precedence, dictionaries) were
made on train and dev or come from a source outside the dataset.

Usage:
    python -m src.baseline.run_baseline
"""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from seqeval.metrics.sequence_labeling import get_entities

from src.baseline.gazetteer import GazetteerMatcher
from src.baseline.spacy_baseline import (
    SPACY_LABEL_MAP,
    SPACY_MODEL,
    BaselinePrediction,
    BaselineTagger,
    load_spacy_pipeline,
    spacy_model_metadata,
)
from src.data.loader import TARGET_CLASSES, Document, load_split_with_target_labels
from src.evaluation.metrics import compute_entity_metrics
from src.utils.env_info import get_environment_info
from src.utils.paths import AGGREGATED_DIR, BASELINE_DIR, GAZETTEERS_DIR, REPORTS_DIR, RUNS_DIR


RUN_NAME = "baseline_spacy_gaz"

# Classes predicted by the gazetteer alone, the only ones where dictionary
# coverage is meaningful
GAZETTEER_CLASSES = ("MALWARE", "GROUP")

TOP_K_SURFACES = 10


def _entities_by_class(bio: list[str]) -> dict[str, set[tuple[int, int]]]:
    """Return the (start, inclusive end) entity spans of a BIO sequence by class."""
    result: dict[str, set[tuple[int, int]]] = {c: set() for c in TARGET_CLASSES}
    for label, start, end in get_entities(bio):
        if label in result:
            result[label].add((start, end))
    return result


def _surface(tokens: list[str], start: int, end: int) -> str:
    return " ".join(tokens[start : end + 1])


def compute_diagnostics(
    documents: list[Document],
    predictions: list[BaselinePrediction],
    predictions_bio: list[list[str]],
    references_bio: list[list[str]],
    matcher: GazetteerMatcher,
) -> dict:
    """Compute per-split diagnostics: span sources, errors and dictionary coverage.

    Separates three causes that look the same in the F1: a name missing from
    the gazetteer, a name listed under the other class, and a name found with
    boundaries different from the gold ones.
    """
    counts = {
        c: {"gold": 0, "pred": 0, "match": 0, "miss": 0, "spurious": 0}
        for c in TARGET_CLASSES
    }
    spurious_surfaces: dict[str, Counter] = {c: Counter() for c in TARGET_CLASSES}
    missed_surfaces: dict[str, Counter] = {c: Counter() for c in TARGET_CLASSES}
    spans_by_source: Counter = Counter()
    spans_by_source_label: dict[str, Counter] = defaultdict(Counter)
    spacy_label_inventory: Counter = Counter()
    conflicts: Counter = Counter()
    coverage = {
        c: {
            "gold_entities": 0,
            "surface_in_gazetteer": 0,
            "surface_in_other_class_list": 0,
        }
        for c in GAZETTEER_CLASSES
    }
    n_tokens = 0

    for document, prediction, pred_bio, gold_bio in zip(
        documents, predictions, predictions_bio, references_bio
    ):
        tokens = [t.text for t in document.tokens]
        n_tokens += len(tokens)

        gold = _entities_by_class(gold_bio)
        pred = _entities_by_class(pred_bio)

        for class_name in TARGET_CLASSES:
            matched = gold[class_name] & pred[class_name]
            counts[class_name]["gold"] += len(gold[class_name])
            counts[class_name]["pred"] += len(pred[class_name])
            counts[class_name]["match"] += len(matched)
            counts[class_name]["miss"] += len(gold[class_name] - matched)
            counts[class_name]["spurious"] += len(pred[class_name] - matched)

            for start, end in pred[class_name] - matched:
                spurious_surfaces[class_name][_surface(tokens, start, end)] += 1
            for start, end in gold[class_name] - matched:
                missed_surfaces[class_name][_surface(tokens, start, end)] += 1

        for span in prediction.spans:
            spans_by_source[span.source] += 1
            spans_by_source_label[span.source][span.label] += 1

        spacy_label_inventory.update(prediction.spacy_label_counts)

        for dropped, winner in prediction.dropped_spacy_spans:
            conflicts[f"spaCy {dropped.label} -> gazetteer {winner.label}"] += 1

        # Coverage counts gold surfaces listed in the dictionary whether or not
        # the matcher produced the span; the gap to recall is matching error
        for class_name in GAZETTEER_CLASSES:
            for start, end in gold[class_name]:
                coverage[class_name]["gold_entities"] += 1
                found = matcher.lookup(_surface(tokens, start, end))
                if found == class_name:
                    coverage[class_name]["surface_in_gazetteer"] += 1
                elif found is not None:
                    coverage[class_name]["surface_in_other_class_list"] += 1

    for class_name, block in coverage.items():
        total = block["gold_entities"] or 1
        block["coverage_rate"] = round(block["surface_in_gazetteer"] / total, 4)
        block["note"] = (
            "coverage_rate is the gazetteer's recall ceiling on this "
            "class: the share of gold entities whose exact name is in the "
            "dictionary. The actual recall cannot exceed it; the gap between "
            "the two measures what matching loses (different boundaries, or "
            "a surface form absorbed by a longer match)."
        )

    return {
        "n_documents": len(documents),
        "n_tokens": n_tokens,
        "entity_counts": counts,
        "spans_by_source": dict(spans_by_source),
        "spans_by_source_and_label": {
            source: dict(labels) for source, labels in spans_by_source_label.items()
        },
        "spacy_label_inventory": dict(spacy_label_inventory.most_common()),
        "conflicts_resolved_for_gazetteer": dict(conflicts.most_common()),
        "gazetteer_coverage": coverage,
        "top_spurious_surfaces": {
            c: spurious_surfaces[c].most_common(TOP_K_SURFACES) for c in TARGET_CLASSES
        },
        "top_missed_surfaces": {
            c: missed_surfaces[c].most_common(TOP_K_SURFACES) for c in TARGET_CLASSES
        },
    }


def evaluate_split(tagger: BaselineTagger, split: str) -> dict:
    """Run and evaluate the baseline on one split."""
    documents = load_split_with_target_labels(split)
    print(f"\nSplit {split}: {len(documents)} documents")

    predictions = tagger.predict_documents(documents)
    predictions_bio = [p.bio for p in predictions]
    references_bio = [[t.target_label for t in d.tokens] for d in documents]

    metrics = compute_entity_metrics(predictions_bio, references_bio)
    diagnostics = compute_diagnostics(
        documents, predictions, predictions_bio, references_bio, tagger.matcher
    )

    print(
        f"  F1 micro {metrics['f1'] * 100:.2f} | "
        f"F1 macro {metrics['f1_macro'] * 100:.2f}"
    )
    return {
        "documents": documents,
        "predictions": predictions,
        "predictions_bio": predictions_bio,
        "references_bio": references_bio,
        "metrics": metrics,
        "diagnostics": diagnostics,
    }


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _transformer_dev_context(paths: list[Path]) -> list[dict]:
    """Read the dev metrics of the fine-tuned models from the multi-seed aggregates.

    Only the dev set is compared here; test results are in final_results.md.
    """
    context: list[dict] = []
    for path in paths:
        payload = _load_json(path)
        if payload is None:
            print(f"  [note] {path} missing: left out of the comparison.")
            continue
        aggregated = payload["aggregated_metrics_dev"]
        context.append(
            {
                "label": payload["aggregation"]["model_label"],
                "source": str(path),
                "n_runs": payload["aggregation"]["n_runs"],
                "f1_micro": aggregated["micro"]["f1"],
                "f1_macro": aggregated["macro"]["f1"],
                "per_class_f1": {
                    c: aggregated["per_class"][c]["f1"] for c in TARGET_CLASSES
                },
            }
        )
    return context


def build_markdown(payload: dict) -> str:
    """Render the Markdown report from the metrics payload."""
    lines: list[str] = []
    a = lines.append

    splits = payload["splits_evaluated"]
    system = payload["system"]
    gaz = payload["gazetteers"]

    a("# Non-transformer baseline: spaCy + MITRE ATT&CK gazetteers")
    a("")
    a(
        "> Generated by `src/baseline/run_baseline.py`. "
        "Do not edit by hand: regenerate it with the command at the end."
    )
    a("")
    a(f"- Generated on: `{payload['run']['finished_at']}`")
    a(f"- Splits evaluated: **{', '.join(splits)}**")
    a(f"- spaCy model: `{payload['environment']['spacy_model']['name']}` "
      f"v{payload['environment']['spacy_model']['version']} "
      f"(spaCy {payload['environment']['spacy_version']})")
    a("")
    a(
        "All metrics are strict entity-level (exact span and class), "
        "computed with the same function used for the fine-tuned models, so "
        "that the two sets of numbers are on the same scale."
    )
    a("")

    # --- 1. What it does ----------------------------------------------------
    a("## 1. What this baseline does")
    a("")
    a(
        "The system has not seen a single training example. It combines two "
        "recognizers that split the four classes between them:"
    )
    a("")
    a("| Class | Recognizer | Why |")
    a("|---|---|---|")
    a(
        "| ORG | spaCy `en_core_web_lg`, label ORG | general NER "
        "class, present in pre-training |"
    )
    a(
        "| LOC | spaCy `en_core_web_lg`, labels GPE + LOC | same; spaCy "
        "separates geopolitical and physical, the dataset merges them |"
    )
    a(
        "| MALWARE | MITRE ATT&CK gazetteer (`malware` objects) | "
        "cyber-specific class: no general NER knows it |"
    )
    a(
        "| GROUP | MITRE ATT&CK gazetteer (`intrusion-set` objects) | same, "
        "with the aliases as the decisive information |"
    )
    a("")
    a(f"**Conflicts:** {system['conflict_policy']}")
    a("")
    a(f"**Gazetteer matching:** {system['matching']['strategy']}. "
      f"{system['matching']['normalization']}")
    a("")
    a(f"**Tokenization:** {system['tokenization']}")
    a("")

    # --- 2. Provenance ------------------------------------------------------
    a("## 2. Gazetteer provenance")
    a("")
    provenance = gaz.get("provenance")
    if provenance is None:
        a("Provenance not available: `data/gazetteers/provenance.json` is missing.")
    else:
        commit = provenance["commit"]
        a("| Item | Value |")
        a("|---|---|")
        a(f"| Source | {provenance['repository']} |")
        a(f"| Domains | {', '.join(provenance['domains'])} |")
        a(f"| Commit | `{commit['sha']}` ({commit['committed_at']}) |")
        a(f"| Built on | {provenance['generated_at']} |")
        for domain, source in provenance["sources"].items():
            # Not every ATT&CK bundle declares the collection name and
            # version; the sha256 still pins the content
            collection = source["attack_collection"]
            name, version = collection.get("name"), collection.get("version")
            described = (
                f"{name} v{version}"
                if name and version
                else "name and version not declared in the bundle"
            )
            a(f"| Collection {domain} | {described} (sha256 `{source['sha256'][:12]}…`) |")
        counts = provenance["counts"]
        a(
            f"| ATT&CK objects used | "
            f"{counts['source_objects']['MALWARE']} malware, "
            f"{counts['source_objects']['GROUP']} groups |"
        )
        a(
            f"| Surface forms in the dictionaries | "
            f"{counts['surface_forms_written']['MALWARE']} malware, "
            f"{counts['surface_forms_written']['GROUP']} groups |"
        )
        a("")
        a("Filters applied to the source:")
        a("")
        for filter_note in provenance["extraction"]["filters"]:
            a(f"- {filter_note}")
        a("")
        collisions = provenance["collisions"]
        a(
            f"**Collisions between the two classes:** {collisions['n_keys_in_both']} "
            f"normalized keys appear both among the malware and among the groups "
            f"(the matching surface forms are more, because different surface "
            f"forms can normalize to the same key). "
            f"{collisions['n_resolved_by_canonical']} were assigned to the "
            f"class where they are the canonical name; "
            f"{collisions['n_excluded_ambiguous']} were excluded from "
            "both dictionaries because they cannot be disambiguated without "
            "context (full list in `data/gazetteers/ambiguous_excluded.txt`)."
        )
        a("")
        a(
            "ATT&CK changes over time: the same commands run in six months "
            "would give different dictionaries and therefore different metrics. "
            "The `.txt` files are versioned in the repository, which is the "
            "definitive freeze; to rebuild them identically from the source:"
        )
        a("")
        a("```bash")
        a(provenance["reproducibility"]["rebuild_command"])
        a("```")
    a("")
    a(
        f"The loaded matcher contains **{gaz['n_keys']} normalized keys** "
        f"({gaz['n_keys_by_label']})."
    )
    a("")

    # --- 3. Results ---------------------------------------------------------
    a("## 3. Results")
    a("")
    a("### 3.1 Global metrics")
    a("")
    a("| Metric | " + " | ".join(splits) + " |")
    a("|---" * (len(splits) + 1) + "|")
    for label, key in (
        ("F1 micro", "f1"),
        ("F1 macro", "f1_macro"),
        ("Precision micro", "precision"),
        ("Recall micro", "recall"),
        ("Precision macro", "precision_macro"),
        ("Recall macro", "recall_macro"),
    ):
        values = " | ".join(
            f"{payload['metrics_document_level'][s][key] * 100:.2f}" for s in splits
        )
        a(f"| {label} | {values} |")
    a("")

    a("### 3.2 Per class")
    a("")
    for split in splits:
        metrics = payload["metrics_document_level"][split]
        a(f"**{split}**")
        a("")
        a("| Class | Support | Precision | Recall | F1 |")
        a("|---|---|---|---|---|")
        for class_name in TARGET_CLASSES:
            block = metrics["per_class"][class_name]
            a(
                f"| {class_name} | {block['support']} | "
                f"{block['precision'] * 100:.2f} | {block['recall'] * 100:.2f} | "
                f"{block['f1'] * 100:.2f} |"
            )
        a("")

    # --- 4. Context ---------------------------------------------------------
    context = payload.get("context_dev_transformers") or []
    a("## 4. Gap to the fine-tuned models (dev)")
    a("")
    if not context:
        a(
            "No multi-seed aggregate available: the comparison needs "
            "the `outputs/aggregated/*_dev.json` files."
        )
    else:
        baseline_dev = payload["metrics_document_level"].get("dev")
        a(
            "This comparison uses the dev set only; test-set results of the "
            "fine-tuned models are reported in `final_results.md`. Transformer "
            "values are mean ± standard deviation over the seeds."
        )
        a("")
        header = "| System | F1 micro | F1 macro | " + " | ".join(TARGET_CLASSES) + " |"
        a(header)
        a("|---" * (3 + len(TARGET_CLASSES)) + "|")
        if baseline_dev:
            per_class = " | ".join(
                f"{baseline_dev['per_class'][c]['f1'] * 100:.2f}" for c in TARGET_CLASSES
            )
            a(
                f"| **baseline (spaCy + gazetteer)** | "
                f"{baseline_dev['f1'] * 100:.2f} | "
                f"{baseline_dev['f1_macro'] * 100:.2f} | {per_class} |"
            )
        for entry in context:
            per_class = " | ".join(
                f"{entry['per_class_f1'][c]['mean'] * 100:.2f} ± "
                f"{entry['per_class_f1'][c]['std'] * 100:.2f}"
                for c in TARGET_CLASSES
            )
            a(
                f"| {entry['label']} ({entry['n_runs']} seeds) | "
                f"{entry['f1_micro']['mean'] * 100:.2f} ± "
                f"{entry['f1_micro']['std'] * 100:.2f} | "
                f"{entry['f1_macro']['mean'] * 100:.2f} ± "
                f"{entry['f1_macro']['std'] * 100:.2f} | {per_class} |"
            )
        if baseline_dev:
            a("")
            a("Difference from the baseline, in points:")
            a("")
            a("| Model | Δ F1 micro | Δ F1 macro | " + " | ".join(TARGET_CLASSES) + " |")
            a("|---" * (3 + len(TARGET_CLASSES)) + "|")
            for entry in context:
                deltas = " | ".join(
                    f"{(entry['per_class_f1'][c]['mean'] - baseline_dev['per_class'][c]['f1']) * 100:+.2f}"
                    for c in TARGET_CLASSES
                )
                a(
                    f"| {entry['label']} | "
                    f"{(entry['f1_micro']['mean'] - baseline_dev['f1']) * 100:+.2f} | "
                    f"{(entry['f1_macro']['mean'] - baseline_dev['f1_macro']) * 100:+.2f} "
                    f"| {deltas} |"
                )
            a("")
            a(
                "The baseline puts the transformers' F1 on a scale. A small Δ "
                "on a class means that on that class the fine-tuned model does "
                "about as well as a dictionary or a general NER. The comparison "
                "is between complete systems, so it does not isolate the effect "
                "of fine-tuning."
            )
    a("")

    # --- 5. Where the errors come from ---------------------------------------
    a("## 5. Where the errors come from")
    a("")
    for split in splits:
        diagnostics = payload["diagnostics"][split]
        a(f"### 5.{splits.index(split) + 1} Split {split}")
        a("")
        a(
            f"{diagnostics['n_documents']} documents, "
            f"{diagnostics['n_tokens']} words. Predicted spans by source: "
            + ", ".join(f"{v} from {k}" for k, v in diagnostics["spans_by_source"].items())
            + "."
        )
        a("")
        a("| Class | Gold | Predicted | Match | Missed | Spurious |")
        a("|---|---|---|---|---|---|")
        for class_name in TARGET_CLASSES:
            block = diagnostics["entity_counts"][class_name]
            a(
                f"| {class_name} | {block['gold']} | {block['pred']} | "
                f"{block['match']} | {block['miss']} | {block['spurious']} |"
            )
        a("")
        a("**Dictionary coverage (recall ceiling of the gazetteer)**")
        a("")
        a("| Class | Gold entities | Name in the dictionary | Coverage | Actual recall |")
        a("|---|---|---|---|---|")
        for class_name in GAZETTEER_CLASSES:
            block = diagnostics["gazetteer_coverage"][class_name]
            recall = payload["metrics_document_level"][split]["per_class"][class_name]["recall"]
            a(
                f"| {class_name} | {block['gold_entities']} | "
                f"{block['surface_in_gazetteer']} | "
                f"{block['coverage_rate'] * 100:.1f}% | {recall * 100:.1f}% |"
            )
        a("")
        a(
            "Coverage is the highest recall the gazetteer could reach with "
            "perfect matching: it tells how much of what is missed was already "
            "missing from the dictionary. The gap between coverage and actual "
            "recall comes from matching instead (boundaries different from the "
            "gold ones, or a surface form absorbed by a longer match)."
        )
        a("")
        conflicts = diagnostics["conflicts_resolved_for_gazetteer"]
        if conflicts:
            a("**Conflicts resolved in favor of the gazetteer**")
            a("")
            a("| Conflict | Occurrences |")
            a("|---|---|")
            for key, count in conflicts.items():
                a(f"| {key} | {count} |")
            a("")
        a("**Labels produced by spaCy** (before the mapping)")
        a("")
        a("| Label | Spans | Mapped to |")
        a("|---|---|---|")
        for label, count in list(diagnostics["spacy_label_inventory"].items())[:12]:
            a(f"| {label} | {count} | {SPACY_LABEL_MAP.get(label, '—')} |")
        a("")
        a("**Most frequent wrongly predicted surface forms**")
        a("")
        for class_name in TARGET_CLASSES:
            top = diagnostics["top_spurious_surfaces"][class_name]
            if not top:
                continue
            listed = ", ".join(f"`{s}` ×{n}" for s, n in top[:6])
            a(f"- {class_name}: {listed}")
        a("")
        a("**Most frequently missed gold entities**")
        a("")
        for class_name in TARGET_CLASSES:
            top = diagnostics["top_missed_surfaces"][class_name]
            if not top:
                continue
            listed = ", ".join(f"`{s}` ×{n}" for s, n in top[:6])
            a(f"- {class_name}: {listed}")
        a("")

    # --- 6. Mapping ----------------------------------------------------------
    evidence = payload.get("mapping_evidence")
    a("## 6. Check of the spaCy label mapping")
    a("")
    if evidence is None:
        a(
            "Evidence not available. Generate it with "
            "`python -m src.baseline.analyze_spacy_mapping`."
        )
    else:
        a(
            f"Measured on {', '.join(evidence['splits'])} "
            f"({evidence['documents_analyzed']} documents). The test set takes "
            "no part in this check: the mapping is a design choice."
        )
        a("")
        a("| Gold class | Gold entities | spaCy labels on the same span (exact matches) |")
        a("|---|---|---|")
        for class_name in TARGET_CLASSES:
            block = evidence["gold_to_spacy"][class_name]
            top = sorted(block["exact"].items(), key=lambda kv: -kv[1])[:4]
            described = ", ".join(f"{label} {n}" for label, n in top) or "none"
            a(f"| {class_name} | {block['n_gold']} | {described} |")
        a("")
        ceiling = evidence["mapping_recall_ceiling"]
        a(
            "Share of gold entities whose exact span gets from spaCy "
            "a label mapped to the right class: "
            + ", ".join(
                f"**{c}** {ceiling[c]['rate'] * 100:.1f}%" for c in TARGET_CLASSES
            )
            + "."
        )
        a("")
        a(
            "For MALWARE and GROUP the value is low by construction: no "
            "spaCy label maps to them, which is why the gazetteer exists. "
            "For ORG and LOC the value is the recall ceiling that the spaCy "
            "component of the baseline cannot exceed."
        )
    a("")

    # --- 7. Reading ---------------------------------------------------------
    a("## 7. How to read these numbers")
    a("")
    a(
        "1. **The baseline is a reference, not a competitor.** It puts the "
        "fine-tuned models on a scale. On a single class it can be "
        "competitive, as on MALWARE, where a well-built dictionary already "
        "covers many names; this does not by itself point to a problem in "
        "the experiment."
    )
    a(
        "2. **The test set is evaluated here, and this is no exception to the "
        "freeze rule.** The rule prevents the test set from influencing "
        "choices. This system has no choices to influence: no learned "
        "parameters, no checkpoint, no threshold. Its rules and its "
        "dictionaries were fixed beforehand and elsewhere."
    )
    a(
        "3. **The two halves of the baseline fail for different reasons.** "
        "On ORG and LOC the limit is a general NER that does not know the "
        "domain; on MALWARE and GROUP it is the coverage of a dictionary and "
        "the complete lack of context. Reading the four F1 scores as a single "
        "number hides exactly the interesting information."
    )
    a(
        "4. **The gazetteer cannot disambiguate.** A name that is both a "
        "malware and a group is excluded; a malware name that is also a "
        "common English word is predicted wherever it appears. Both are "
        "structural defects of a system without context, and they are "
        "what fine-tuning addresses."
    )
    a("")

    a("---")
    a("")
    a("To regenerate this document:")
    a("")
    a("```bash")
    a(payload["run"]["command"])
    a("```")
    a("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev", "test"],
        choices=["train", "dev", "test"],
    )
    parser.add_argument("--spacy-model", default=SPACY_MODEL)
    parser.add_argument("--gazetteer-dir", type=Path, default=GAZETTEERS_DIR)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / RUN_NAME)
    parser.add_argument(
        "--report", type=Path, default=REPORTS_DIR / "baseline_metrics.md"
    )
    parser.add_argument(
        "--compare-dev",
        nargs="*",
        type=Path,
        default=[AGGREGATED_DIR / "roberta_dev.json", AGGREGATED_DIR / "securebert_dev.json"],
        help="Multi-seed aggregates used as dev context. Missing files are "
        "skipped.",
    )
    parser.add_argument(
        "--mapping-evidence",
        type=Path,
        default=BASELINE_DIR / "spacy_mapping_evidence.json",
        help="Evidence on the spaCy label mapping, if already generated.",
    )
    args = parser.parse_args()

    started_at = datetime.now()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading spaCy ({args.spacy_model})...")
    nlp = load_spacy_pipeline(args.spacy_model)
    print(f"  active components: {nlp.pipe_names}")

    print(f"Loading the gazetteers from {args.gazetteer_dir}")
    matcher = GazetteerMatcher.from_directory(args.gazetteer_dir)
    print(f"  {len(matcher)} normalized keys: {matcher.n_keys_by_label()}")
    if matcher.skipped_short:
        print(f"  [note] {len(matcher.skipped_short)} surface forms too short, skipped")

    tagger = BaselineTagger(nlp=nlp, matcher=matcher)

    results = {split: evaluate_split(tagger, split) for split in args.splits}
    finished_at = datetime.now()

    provenance = _load_json(args.gazetteer_dir / "provenance.json")
    mapping_evidence = _load_json(args.mapping_evidence)
    if mapping_evidence is None:
        print(f"\n[note] {args.mapping_evidence} missing: the report will omit it.")

    command = "python -m src.baseline.run_baseline"
    if args.splits != ["dev", "test"]:
        command += " --splits " + " ".join(args.splits)

    payload = {
        "run": {
            "name": RUN_NAME,
            "type": "rule_based_baseline",
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "duration_seconds": round((finished_at - started_at).total_seconds(), 1),
            "output_dir": str(args.output_dir),
            "command": command,
            "note": (
                "System without training: no seed, no checkpoint, no "
                "hyperparameters. The schema of this file differs from the "
                "training runs because there is no model to describe, and it "
                "must not be aggregated with them."
            ),
        },
        "system": {
            "components": {
                "ORG": f"spaCy {args.spacy_model} (label ORG)",
                "LOC": f"spaCy {args.spacy_model} (labels GPE + LOC)",
                "MALWARE": "MITRE ATT&CK gazetteer (STIX 'malware' objects)",
                "GROUP": "MITRE ATT&CK gazetteer (STIX 'intrusion-set' objects)",
            },
            "spacy_label_map": SPACY_LABEL_MAP,
            "conflict_policy": (
                "on any word overlap between a gazetteer span and a spaCy "
                "span the gazetteer wins, and the spaCy span is dropped "
                "whole (not truncated)."
            ),
            "tokenization": (
                "spaCy receives a Doc built on the dataset words, not on the "
                "raw text: spans come out as word indices and the alignment "
                "with the gold labels is the identity."
            ),
            "matching": {
                "strategy": "leftmost-longest, non-overlapping spans",
                "normalization": (
                    "Whole windows of normalized words (lowercase, spaces "
                    "removed) are compared with keys normalized the same way: "
                    "matching ignores case and spacing, and word boundaries "
                    "are respected by construction."
                ),
                "max_span_tokens": matcher.max_span_tokens,
            },
        },
        "gazetteers": {
            "directory": str(args.gazetteer_dir),
            "n_keys": len(matcher),
            "n_keys_by_label": matcher.n_keys_by_label(),
            "provenance": provenance,
        },
        "environment": {
            **get_environment_info(),
            "spacy_version": __import__("spacy").__version__,
            "spacy_model": spacy_model_metadata(nlp),
        },
        "splits_evaluated": args.splits,
        "metrics_document_level": {s: results[s]["metrics"] for s in args.splits},
        "diagnostics": {s: results[s]["diagnostics"] for s in args.splits},
        "context_dev_transformers": (
            _transformer_dev_context(args.compare_dev) if "dev" in args.splits else []
        ),
        "mapping_evidence": mapping_evidence,
        "test_set_policy": (
            "The test set is evaluated in this run. This does not break its "
            "freeze: the baseline has no parameters, checkpoints or thresholds "
            "that the test set could influence, and its design choices "
            "(mapping, conflicts, dictionaries) were made on train and dev or "
            "come from a source outside the dataset."
        ),
    }

    metrics_path = args.output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nMetrics saved to {metrics_path}")

    # Same format as the training predictions, so the error analysis tools
    # apply unchanged; `predicted_spans` adds the source of each span, to
    # attribute an error to spaCy or to the gazetteer later
    for split in args.splits:
        documents = results[split]["documents"]
        predictions = results[split]["predictions"]
        dump = [
            {
                "document_id": doc_id,
                "tokens": [t.text for t in documents[doc_id].tokens],
                "gold": results[split]["references_bio"][doc_id],
                "predicted": results[split]["predictions_bio"][doc_id],
                "predicted_spans": [
                    {
                        "start": s.start,
                        "end": s.end,
                        "label": s.label,
                        "source": s.source,
                        "text": s.text,
                    }
                    for s in predictions[doc_id].spans
                ],
            }
            for doc_id in range(len(documents))
        ]
        path = args.output_dir / f"predictions_{split}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dump, f, indent=2, ensure_ascii=False)
        print(f"Predictions for {split} saved to {path}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(build_markdown(payload))
    print(f"Report saved to {args.report}")

    print("\n=== Baseline: summary ===")
    for split in args.splits:
        metrics = results[split]["metrics"]
        print(
            f"  {split:<5} F1 micro {metrics['f1'] * 100:6.2f} | "
            f"F1 macro {metrics['f1_macro'] * 100:6.2f} | "
            + " ".join(
                f"{c} {metrics['per_class'][c]['f1'] * 100:5.2f}"
                for c in TARGET_CLASSES
            )
        )


if __name__ == "__main__":
    main()