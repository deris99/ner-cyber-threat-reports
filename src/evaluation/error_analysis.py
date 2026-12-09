"""Qualitative error analysis on the test set.

Reads only the saved word-level predictions, so no model is reloaded. The
per-entity categorization follows the error breakdown convention, and an
assert checks the example counts against the official breakdown. Examples
are sorted by (document, span start) and the first N are kept, so reruns
are stable; each carries its context (host sentence plus one on each side)
and an automatic diagnostic. Views: examples per category, divergent cases
between the models, GROUP/ORG and MALWARE/GROUP confusions, the original
annotation under spurious predictions, casing, multi-word entities,
punctuation-only boundary errors, per-class F1 against the paper.

Usage:
    python -m src.evaluation.error_analysis
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data.loader import (
    COL_CYSEC,
    COL_GENERAL,
    TARGET_CLASSES,
    parse_bio_file,
)
from src.evaluation.confusion import build_error_breakdown
from src.evaluation.entities import extract_entities_strict, full_metrics_from_bio
from src.utils.env_info import get_environment_info
from src.utils.paths import (
    AGGREGATED_DIR,
    PREDICTIONS_DIR,
    REPORTS_DIR,
    TEST_BIO,
    as_project_relative,
)

# Seeds averaged in the per-class F1 comparison, so it does not rest on one seed
DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1024)

# Examples per (category, model): enough to see a pattern, few enough to read
N_EXAMPLES = 8

# The best seed selected on the dev set is read from the aggregate, as in
# confusion.py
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

# Original AnnoCTR classes remapped to 'O' in this project, with the ner_bio
# column that holds each (see the loader); they show what a spurious
# prediction actually lands on
EXCLUDED_ANNOTATION_COLUMNS: tuple[tuple[str, int], ...] = (
    ("TOOL", COL_CYSEC),         # Dual-use tools, the most relevant case
    ("CON", COL_CYSEC),          # Cyber concepts
    ("TACTIC", COL_CYSEC),
    ("TECHNIQUE", COL_CYSEC),
    ("SECTOR", COL_GENERAL),     # Industry sector, on the general layer
    ("CodeSnippet", 1),          # Column 2: code snippet
    ("DATE", 2),                 # Column 3: TIMEX/date
)

ERROR_CATEGORIES = ("type", "boundary", "missed", "spurious")

# Sentence terminators used to approximate the context around an entity
SENTENCE_ENDERS = {".", "!", "?"}

# Tokens that take no space before (closing punctuation) or after (opening
# brackets) when detokenizing for display
_NO_SPACE_BEFORE = {",", ".", ";", ":", "!", "?", ")", "]", "}", "%", "'s", "’s"}
_NO_SPACE_AFTER = {"(", "[", "{"}


# ---------------------------------------------------------------------------
# I/O and basic helpers
# ---------------------------------------------------------------------------


def _load_prediction_docs(path: Path) -> list[dict]:
    """Load a full prediction file (tokens, gold, predicted)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _best_seed(aggregate_path: Path) -> int:
    """Return the best seed (dev F1 macro) from the multi-seed aggregate."""
    with open(aggregate_path, encoding="utf-8") as f:
        return json.load(f)["best_seed"]["seed"]


def _detokenize(tokens: list[str]) -> str:
    """Join tokens into readable text; used for display only, never for counts.

    Omits the space before closing punctuation and after opening brackets.
    """
    out = ""
    for i, tok in enumerate(tokens):
        if i == 0:
            out = tok
            continue
        if tok in _NO_SPACE_BEFORE or (out and out[-1] in _NO_SPACE_AFTER):
            out += tok
        else:
            out += " " + tok
    return out


def _sentence_spans(tokens: list[str]) -> list[tuple[int, int]]:
    """Return approximate sentence bounds (inclusive), split on punctuation.

    The bounds only choose the context shown with each example, so a real
    sentence segmenter is not needed.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for i, tok in enumerate(tokens):
        if tok in SENTENCE_ENDERS:
            spans.append((start, i))
            start = i + 1
    if start < len(tokens):
        spans.append((start, len(tokens) - 1))
    return spans


def _context_window(
    tokens: list[str], span_start: int, span_end: int, sent_pad: int = 1
) -> tuple[int, int]:
    """Return the token window around a span: its sentence plus `sent_pad` on each side.

    Windows longer than 60 tokens are cut to 30 tokens on each side of the span.
    """
    sents = _sentence_spans(tokens)
    # Sentence that contains the span start
    host = 0
    for idx, (s, e) in enumerate(sents):
        if s <= span_start <= e:
            host = idx
            break
    lo = max(0, host - sent_pad)
    hi = min(len(sents) - 1, host + sent_pad)
    win_start = sents[lo][0] if sents else 0
    win_end = sents[hi][1] if sents else len(tokens) - 1
    if win_end - win_start > 60:
        win_start = max(win_start, span_start - 30)
        win_end = min(win_end, span_end + 30)
    return win_start, win_end


def _marked_context(
    tokens: list[str],
    win_start: int,
    win_end: int,
    marks: list[tuple[str, str, int, int]],
) -> str:
    """Render the context window with markers around the relevant spans.

    `marks` holds (open, close, start, end) tuples: the opening marker goes
    before token `start`, the closing one after token `end`. Overlapping
    spans, as in a boundary error, give nested markers.
    """
    prefix = {i: "" for i in range(win_start, win_end + 1)}
    suffix = {i: "" for i in range(win_start, win_end + 1)}
    for open_m, close_m, s, e in marks:
        if win_start <= s <= win_end:
            prefix[s] = open_m + prefix[s]
        if win_start <= e <= win_end:
            suffix[e] = suffix[e] + close_m
    pieces = [f"{prefix[i]}{tokens[i]}{suffix[i]}" for i in range(win_start, win_end + 1)]
    return _detokenize(pieces)


# ---------------------------------------------------------------------------
# Per-entity categorization (same convention as the error breakdown)
# ---------------------------------------------------------------------------


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Return True if two spans (inclusive bounds) share at least one word."""
    return a[0] <= b[1] and b[0] <= a[1]


def _gold_status(
    gold: tuple[str, int, int],
    pred_span_map: dict[tuple[int, int], str],
    pred_intervals: list[tuple[int, int]],
) -> tuple[str, tuple[str, int, int] | None]:
    """Return the status of a gold entity and the prediction behind it, if any.

    'correct': a prediction with the same bounds and type; 'type': same
    bounds, other type; 'boundary': no exact match but an overlapping
    prediction; 'missed': no overlapping prediction. Used by the gold-centric
    views (divergent cases, casing, multi-word entities).
    """
    _, gs, ge = gold
    key = (gs, ge)
    if key in pred_span_map:
        plabel = pred_span_map[key]
        return ("correct" if plabel == gold[0] else "type"), (plabel, gs, ge)
    for ps, pe in pred_intervals:
        if _spans_overlap((gs, ge), (ps, pe)):
            return "boundary", (pred_span_map[(ps, pe)], ps, pe)
    return "missed", None


def _build_example(
    doc_id: int,
    tokens: list[str],
    gold_ent: tuple[str, int, int] | None,
    pred_ent: tuple[str, int, int] | None,
    diagnostic: str,
) -> dict:
    """Build the payload of one example, with marked context and diagnostic."""
    ref = gold_ent or pred_ent
    assert ref is not None
    _, rs, re_ = ref
    win_start, win_end = _context_window(tokens, rs, re_)

    marks: list[tuple[str, str, int, int]] = []
    gold_text = pred_text = None
    gold_type = pred_type = None
    gold_span = pred_span = None
    if gold_ent is not None:
        gt, gs, ge = gold_ent
        gold_text = _detokenize(tokens[gs : ge + 1])
        gold_type, gold_span = gt, [gs, ge]
        marks.append((f"⟦{gt}: ", "⟧", gs, ge))
    if pred_ent is not None:
        pt, ps, pe = pred_ent
        pred_text = _detokenize(tokens[ps : pe + 1])
        pred_type, pred_span = pt, [ps, pe]
        marks.append((f"⟨{pt}: ", "⟩", ps, pe))

    return {
        "document_id": doc_id,
        "gold_span": gold_span,
        "gold_type": gold_type,
        "gold_text": gold_text,
        "pred_span": pred_span,
        "pred_type": pred_type,
        "pred_text": pred_text,
        "context": _marked_context(tokens, win_start, win_end, marks),
        "diagnostic": diagnostic,
    }


def _boundary_diag(gold_ent, pred_ent) -> str:
    """Describe how far the predicted span is from the gold bounds, on each side."""
    _, gs, ge = gold_ent
    _, ps, pe = pred_ent
    dl = ps - gs   # >0: the prediction starts later and loses words on the left
    dr = pe - ge   # <0: the prediction ends earlier and loses words on the right
    parts = []
    if dl > 0:
        parts.append(f"loses {dl} word(s) on the left")
    elif dl < 0:
        parts.append(f"adds {-dl} word(s) on the left")
    if dr < 0:
        parts.append(f"loses {-dr} word(s) on the right")
    elif dr > 0:
        parts.append(f"adds {dr} word(s) on the right")
    if not parts:
        parts.append("misaligned bounds")
    return "boundary: " + ", ".join(parts)


def categorize_run(doc: dict) -> dict[str, list[dict]]:
    """Return the error examples of one document, by category.

    Same convention as the aggregate breakdown. Prediction side: an exact
    match is correct or type, an overlap without exact match is boundary, no
    overlap is spurious. Gold side: a gold entity with no overlap is missed;
    partial overlaps are already counted as boundary on the prediction side.
    """
    tokens = doc["tokens"]
    doc_id = doc["document_id"]
    gold_ents = extract_entities_strict(doc["gold"])
    pred_ents = extract_entities_strict(doc["predicted"])
    gold_span_map = {(s, e): lab for lab, s, e in gold_ents}
    pred_span_map = {(s, e): lab for lab, s, e in pred_ents}
    gold_intervals = [(s, e) for _, s, e in gold_ents]
    pred_intervals = [(s, e) for _, s, e in pred_ents]

    out: dict[str, list[dict]] = {c: [] for c in ERROR_CATEGORIES}

    for lab, s, e in pred_ents:
        if (s, e) in gold_span_map:
            if gold_span_map[(s, e)] != lab:  # Type error
                gold_ent = (gold_span_map[(s, e)], s, e)
                diag = f"type: exact span, gold {gold_span_map[(s, e)]} predicted {lab}"
                out["type"].append(_build_example(doc_id, tokens, gold_ent, (lab, s, e), diag))
        else:
            overlap = next(
                ((gs, ge) for gs, ge in gold_intervals if _spans_overlap((s, e), (gs, ge))),
                None,
            )
            if overlap is not None:  # Boundary error
                gold_ent = (gold_span_map[overlap], overlap[0], overlap[1])
                out["boundary"].append(
                    _build_example(doc_id, tokens, gold_ent, (lab, s, e), _boundary_diag(gold_ent, (lab, s, e)))
                )
            else:  # Spurious
                diag = f"spurious: no gold entity overlaps the predicted {lab} span"
                out["spurious"].append(_build_example(doc_id, tokens, None, (lab, s, e), diag))

    for lab, s, e in gold_ents:
        if (s, e) in pred_span_map:
            continue
        if not any(_spans_overlap((s, e), pi) for pi in pred_intervals):  # Missed
            diag = f"missed: gold {lab} with no overlapping prediction"
            out["missed"].append(_build_example(doc_id, tokens, (lab, s, e), None, diag))

    return out


def build_examples_for_model(docs: list[dict], n: int) -> tuple[dict, dict]:
    """Collect the examples of all documents and keep the first `n` per category.

    The order is deterministic. Also returns the total count per category,
    which is checked against the official breakdown.
    """
    all_by_cat: dict[str, list[dict]] = {c: [] for c in ERROR_CATEGORIES}
    for doc in docs:
        cat = categorize_run(doc)
        for c in ERROR_CATEGORIES:
            all_by_cat[c].extend(cat[c])

    counts = {c: len(all_by_cat[c]) for c in ERROR_CATEGORIES}

    selected: dict[str, list[dict]] = {}
    for c in ERROR_CATEGORIES:
        ordered = sorted(all_by_cat[c], key=lambda ex: (ex["document_id"], _sort_key(ex)))
        selected[c] = ordered[:n]
    return selected, counts


def _sort_key(ex: dict) -> tuple[int, int]:
    """Return the secondary sort key, the bounds of the reference span."""
    span = ex["gold_span"] or ex["pred_span"]
    return (span[0], span[1])


# ---------------------------------------------------------------------------
# Known confusions (type errors between class pairs)
# ---------------------------------------------------------------------------


def mine_confusion_pairs(docs: list[dict], pairs: list[tuple[str, str]], n: int) -> dict:
    """Collect exact-span type errors for each requested (gold, pred) class pair.

    These are the known semantic confusions of the domain (GROUP↔ORG,
    MALWARE↔GROUP).
    """
    result: dict[str, list[dict]] = {f"{g}_as_{p}": [] for g, p in pairs}
    for doc in docs:
        tokens = doc["tokens"]
        doc_id = doc["document_id"]
        gold_span_map = {(s, e): lab for lab, s, e in extract_entities_strict(doc["gold"])}
        for lab, s, e in extract_entities_strict(doc["predicted"]):
            if (s, e) in gold_span_map and gold_span_map[(s, e)] != lab:
                gl = gold_span_map[(s, e)]
                key = f"{gl}_as_{lab}"
                if key in result:
                    diag = f"gold {gl} classified as {lab} (exact span)"
                    result[key].append(
                        _build_example(doc_id, tokens, (gl, s, e), (lab, s, e), diag)
                    )
    for key in result:
        result[key] = sorted(result[key], key=lambda ex: (ex["document_id"], _sort_key(ex)))[:n]
    return result


# ---------------------------------------------------------------------------
# Origin of spurious predictions (real TOOL entities counted as spurious)
# ---------------------------------------------------------------------------


def _original_annotations_for_span(
    raw_tokens, s: int, e: int
) -> set[str]:
    """Return the original AnnoCTR classes, excluded here, found on tokens [s, e].

    Reads the column of each excluded class and strips the B-/I- prefix. This
    shows whether a spurious prediction actually lands on a real entity of an
    excluded class.
    """
    found: set[str] = set()
    for i in range(s, e + 1):
        if i >= len(raw_tokens):
            break
        labels = raw_tokens[i].raw_labels
        for name, col in EXCLUDED_ANNOTATION_COLUMNS:
            if col < len(labels):
                tag = labels[col]
                if tag.startswith(("B-", "I-")) and tag[2:] == name:
                    found.add(name)
    return found


def analyze_spurious_origin(docs: list[dict], raw_docs, n: int) -> dict:
    """Classify each spurious prediction by what it hits in the original dataset.

    The original class is TOOL, SECTOR, TIMEX and so on, or none
    ('truly_spurious'). Returns a histogram and some spurious predictions that
    hit a real TOOL.
    """
    histogram = {name: 0 for name, _ in EXCLUDED_ANNOTATION_COLUMNS}
    histogram["truly_spurious"] = 0
    tool_examples: list[dict] = []

    for doc in docs:
        doc_id = doc["document_id"]
        tokens = doc["tokens"]
        raw_tokens = raw_docs[doc_id].tokens
        gold_ents = extract_entities_strict(doc["gold"])
        gold_intervals = [(s, e) for _, s, e in gold_ents]
        for lab, s, e in extract_entities_strict(doc["predicted"]):
            if (s, e) in {(gs, ge) for _, gs, ge in gold_ents}:
                continue
            if any(_spans_overlap((s, e), gi) for gi in gold_intervals):
                continue  # Boundary error, not spurious
            original = _original_annotations_for_span(raw_tokens, s, e)
            if not original:
                histogram["truly_spurious"] += 1
            else:
                for name in original:
                    histogram[name] += 1
                if "TOOL" in original and len(tool_examples) < n * 3:
                    diag = f"predicted {lab}, TOOL in the original annotation (class remapped to O)"
                    tool_examples.append(_build_example(doc_id, tokens, None, (lab, s, e), diag))

    tool_examples = sorted(tool_examples, key=lambda ex: (ex["document_id"], _sort_key(ex)))[:n]
    return {"by_original_annotation": histogram, "examples_tool": tool_examples}


# ---------------------------------------------------------------------------
# Divergent cases between the two models (best seed of each)
# ---------------------------------------------------------------------------


def find_divergences(
    roberta_docs: list[dict], securebert_docs: list[dict], n: int
) -> dict:
    """Find the gold entities on which the two models behave differently.

    Three buckets: SecureBERT right and RoBERTa wrong, the reverse, and both
    wrong in different ways. Each model is represented by its best seed, as
    in confusion.py.
    """
    buckets: dict[str, list[dict]] = {
        "securebert_right_roberta_wrong": [],
        "roberta_right_securebert_wrong": [],
        "both_wrong_differently": [],
    }

    for rb_doc, sb_doc in zip(roberta_docs, securebert_docs):
        assert rb_doc["document_id"] == sb_doc["document_id"]
        doc_id = rb_doc["document_id"]
        tokens = rb_doc["tokens"]
        gold_ents = extract_entities_strict(rb_doc["gold"])

        rb_pred = extract_entities_strict(rb_doc["predicted"])
        sb_pred = extract_entities_strict(sb_doc["predicted"])
        rb_map = {(s, e): lab for lab, s, e in rb_pred}
        sb_map = {(s, e): lab for lab, s, e in sb_pred}
        rb_int = [(s, e) for _, s, e in rb_pred]
        sb_int = [(s, e) for _, s, e in sb_pred]

        for gold in gold_ents:
            rb_status, rb_resp = _gold_status(gold, rb_map, rb_int)
            sb_status, sb_resp = _gold_status(gold, sb_map, sb_int)
            rb_ok = rb_status == "correct"
            sb_ok = sb_status == "correct"

            payload = _divergence_payload(doc_id, tokens, gold, rb_status, rb_resp, sb_status, sb_resp)
            if sb_ok and not rb_ok:
                buckets["securebert_right_roberta_wrong"].append(payload)
            elif rb_ok and not sb_ok:
                buckets["roberta_right_securebert_wrong"].append(payload)
            elif (not rb_ok) and (not sb_ok) and (rb_status, rb_resp) != (sb_status, sb_resp):
                buckets["both_wrong_differently"].append(payload)

    for key in buckets:
        buckets[key] = sorted(buckets[key], key=lambda ex: (ex["document_id"], ex["gold_span"][0]))[:n]
    return buckets


def _divergence_payload(doc_id, tokens, gold, rb_status, rb_resp, sb_status, sb_resp) -> dict:
    gt, gs, ge = gold
    win_start, win_end = _context_window(tokens, gs, ge)
    marks = [(f"⟦{gt}: ", "⟧", gs, ge)]

    def _side(status, resp):
        if resp is None:
            return {"status": status, "pred_type": None, "pred_span": None, "pred_text": None}
        pl, ps, pe = resp
        return {
            "status": status,
            "pred_type": pl,
            "pred_span": [ps, pe],
            "pred_text": _detokenize(tokens[ps : pe + 1]),
        }

    return {
        "document_id": doc_id,
        "gold_type": gt,
        "gold_span": [gs, ge],
        "gold_text": _detokenize(tokens[gs : ge + 1]),
        "roberta": _side(rb_status, rb_resp),
        "securebert": _side(sb_status, sb_resp),
        "context": _marked_context(tokens, win_start, win_end, marks),
        "diagnostic": f"RoBERTa={rb_status}, SecureBERT={sb_status}",
    }


# ---------------------------------------------------------------------------
# Casing and multi-word entities (gold-centric views, per model)
# ---------------------------------------------------------------------------


def _gold_statuses(doc: dict) -> list[tuple[tuple[str, int, int], str]]:
    """Return the gold-centric status of every gold entity in the document."""
    pred_ents = extract_entities_strict(doc["predicted"])
    pred_map = {(s, e): lab for lab, s, e in pred_ents}
    pred_int = [(s, e) for _, s, e in pred_ents]
    return [(g, _gold_status(g, pred_map, pred_int)[0]) for g in extract_entities_strict(doc["gold"])]


def analyze_casing(docs: list[dict], n: int) -> dict:
    """Compare recall on lowercase and cased gold entities.

    Recall is the share recognized with exact bounds and type, overall and on
    the two cyber classes, where "wannacry" vs "WannaCry" matters most. Also
    collects all-lowercase cyber entities and whether they were recognized.
    """
    def _bucket(text: str) -> str:
        letters = [ch for ch in text if ch.isalpha()]
        if letters and all(ch.islower() for ch in letters):
            return "lower"
        return "cased"

    stats = {
        scope: {"lower": [0, 0], "cased": [0, 0]}  # [recognized, total]
        for scope in ("all", "MALWARE", "GROUP")
    }
    lower_cyber_examples: list[dict] = []

    for doc in docs:
        tokens = doc["tokens"]
        doc_id = doc["document_id"]
        for (gt, gs, ge), status in _gold_statuses(doc):
            surface = _detokenize(tokens[gs : ge + 1])
            b = _bucket(surface)
            hit = 1 if status == "correct" else 0
            stats["all"][b][0] += hit
            stats["all"][b][1] += 1
            if gt in ("MALWARE", "GROUP"):
                stats[gt][b][0] += hit
                stats[gt][b][1] += 1
                if b == "lower" and len(lower_cyber_examples) < n * 4:
                    win_start, win_end = _context_window(tokens, gs, ge)
                    lower_cyber_examples.append(
                        {
                            "document_id": doc_id,
                            "gold_type": gt,
                            "gold_text": surface,
                            "recognized": bool(hit),
                            "status": status,
                            "context": _marked_context(
                                tokens, win_start, win_end, [(f"⟦{gt}: ", "⟧", gs, ge)]
                            ),
                        }
                    )

    def _rate(pair):
        hit, tot = pair
        return {"recognized": hit, "total": tot, "recall": round(hit / tot * 100, 2) if tot else None}

    result = {scope: {b: _rate(stats[scope][b]) for b in ("lower", "cased")} for scope in stats}
    result["examples_lower_cyber"] = sorted(
        lower_cyber_examples, key=lambda ex: (ex["document_id"], ex["gold_text"].lower())
    )[: n * 2]
    return result


def analyze_multitoken(docs: list[dict]) -> dict:
    """Count the statuses of single-word and multi-word gold entities.

    The boundary rate on multi-word entities measures how often they are
    recognized only in part.
    """
    result = {
        bucket: {s: 0 for s in ("correct", "type", "boundary", "missed")}
        for bucket in ("single", "multi")
    }
    per_class = {
        c: {bucket: {s: 0 for s in ("correct", "type", "boundary", "missed")} for bucket in ("single", "multi")}
        for c in TARGET_CLASSES
    }

    for doc in docs:
        for (gt, gs, ge), status in _gold_statuses(doc):
            bucket = "single" if gs == ge else "multi"
            result[bucket][status] += 1
            per_class[gt][bucket][status] += 1

    def _summary(counts: dict) -> dict:
        tot = sum(counts.values())
        return {
            "counts": counts,
            "total": tot,
            "pct": {s: round(counts[s] / tot * 100, 2) if tot else 0.0 for s in counts},
        }

    return {
        "single": _summary(result["single"]),
        "multi": _summary(result["multi"]),
        "per_class": {
            c: {"single": _summary(per_class[c]["single"]), "multi": _summary(per_class[c]["multi"])}
            for c in TARGET_CLASSES
        },
    }

def _is_punct(tok: str) -> bool:
    """Return True if the token has no alphanumeric character."""
    return not any(ch.isalnum() for ch in tok)


def analyze_boundary_punctuation(docs: list[dict]) -> dict:
    """Count the boundary errors that differ from the gold only by edge punctuation.

    Either the gold absorbed a stray punctuation token (a final period, a table
    separator) and the model predicted the clean span, which strict matching
    still penalizes, or the model added the punctuation. Separating them from
    the other boundary errors (errors on multi-word entities) avoids blaming
    the model for annotation noise. The total equals the official boundary count.
    """
    total_boundary = 0
    punct_only = 0
    gold_carries = 0  # The gold holds the extra punctuation, the prediction is clean
    examples: list[dict] = []

    for doc in docs:
        tokens = doc["tokens"]
        doc_id = doc["document_id"]
        gold_ents = extract_entities_strict(doc["gold"])
        pred_ents = extract_entities_strict(doc["predicted"])
        gold_span_map = {(s, e): lab for lab, s, e in gold_ents}
        gold_intervals = [(s, e) for _, s, e in gold_ents]

        for lab, s, e in pred_ents:
            if (s, e) in gold_span_map:
                continue  # Exact match: correct or type, not boundary
            overlap = next(
                ((gs, ge) for gs, ge in gold_intervals if _spans_overlap((s, e), (gs, ge))),
                None,
            )
            if overlap is None:
                continue  # No overlap: spurious, not boundary
            total_boundary += 1
            gs, ge = overlap
            pred_idx = set(range(s, e + 1))
            gold_idx = set(range(gs, ge + 1))
            diff = pred_idx ^ gold_idx  # Tokens in only one of the two spans
            if diff and all(_is_punct(tokens[i]) for i in diff):
                punct_only += 1
                if not (pred_idx - gold_idx):
                    # The prediction adds nothing, so the extra punctuation is in the gold
                    gold_carries += 1
                if len(examples) < 8:
                    examples.append(
                        _build_example(
                            doc_id, tokens,
                            (gold_span_map[overlap], gs, ge), (lab, s, e),
                            "boundary error that differs only by edge punctuation",
                        )
                    )

    pct = round(punct_only / total_boundary * 100, 2) if total_boundary else 0.0
    return {
        "total_boundary": total_boundary,
        "punct_only": punct_only,
        "punct_only_pct": pct,
        "gold_carries_punct": gold_carries,
        "examples": examples,
    }

# ---------------------------------------------------------------------------
# Cyber-specific vs context classes (mean per-class F1)
# ---------------------------------------------------------------------------


def cyber_vs_context(prefix: str, seeds: list[int]) -> dict:
    """Return the per-class F1 mean ± std over the seeds, from the raw predictions.

    Uses the project's strict extractor, which matches seqeval. The numbers
    test the expectation from the literature: context classes (ORG, LOC)
    easier, cyber classes (MALWARE, GROUP) harder.
    """
    per_class_f1: dict[str, list[float]] = {c: [] for c in TARGET_CLASSES}
    micro_f1: list[float] = []
    support: dict[str, int] = {}
    for seed in seeds:
        path = PREDICTIONS_DIR / f"{prefix}{seed}_test.json"
        if not path.exists():
            continue
        docs = _load_prediction_docs(path)
        m = full_metrics_from_bio([d["predicted"] for d in docs], [d["gold"] for d in docs])
        micro_f1.append(m["f1"] * 100)
        for c in TARGET_CLASSES:
            per_class_f1[c].append(m["per_class"][c]["f1"] * 100)
            support[c] = m["per_class"][c]["support"]

    def _ms(vals):
        return {
            "mean": round(float(np.mean(vals)), 2) if vals else None,
            "std": round(float(np.std(vals, ddof=1)), 2) if len(vals) >= 2 else 0.0,
        }

    return {
        "micro": _ms(micro_f1),
        "per_class": {c: {**_ms(per_class_f1[c]), "support": support.get(c)} for c in TARGET_CLASSES},
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_analysis(seeds: list[int], n: int) -> dict:
    """Build the full error analysis payload."""
    raw_docs = parse_bio_file(TEST_BIO)  # Original annotations, for the spurious origin

    models: dict[str, dict] = {}
    examples_by_category: dict[str, dict] = {}
    breakdown_check: dict[str, dict] = {}
    confusion_examples: dict[str, dict] = {}
    spurious_origin: dict[str, dict] = {}
    docs_by_label: dict[str, list[dict]] = {}

    for group in MODEL_GROUPS:
        best = _best_seed(group["aggregate"])
        pred_path = PREDICTIONS_DIR / f"{group['prefix']}{best}_test.json"
        docs = _load_prediction_docs(pred_path)
        docs_by_label[group["label"]] = docs
        models[group["label"]] = {
            "seed": best,
            "predictions_path": as_project_relative(pred_path),
        }

        selected, counts = build_examples_for_model(docs, n)
        examples_by_category[group["label"]] = selected

        # The example counts must match the official breakdown of confusion.py,
        # otherwise the per-entity categorization differs from the aggregate one
        official = build_error_breakdown(
            [d["predicted"] for d in docs], [d["gold"] for d in docs]
        )["counts"]
        for c in ERROR_CATEGORIES:
            assert counts[c] == official[c], (
                f"Inconsistent {c} count for {group['label']}: "
                f"examples={counts[c]} vs official breakdown={official[c]}"
            )
        breakdown_check[group["label"]] = {"per_entity_counts": counts, "official_counts": official}

        confusion_examples[group["label"]] = mine_confusion_pairs(
            docs, [("GROUP", "ORG"), ("ORG", "GROUP"), ("MALWARE", "GROUP"), ("GROUP", "MALWARE")], n
        )
        spurious_origin[group["label"]] = analyze_spurious_origin(docs, raw_docs, n)

    divergent = find_divergences(
        docs_by_label["RoBERTa-base"], docs_by_label["SecureBERT"], n
    )

    casing = {label: analyze_casing(docs_by_label[label], n) for label in docs_by_label}
    multitoken = {label: analyze_multitoken(docs_by_label[label]) for label in docs_by_label}
    boundary_punctuation = {label: analyze_boundary_punctuation(docs_by_label[label]) for label in docs_by_label}

    cyber_context = {
        group["label"]: cyber_vs_context(group["prefix"], seeds) for group in MODEL_GROUPS
    }
    # Reference from the AnnoCTR paper (cyber-only setup, RoBERTa-base row)
    paper_reference = {"ORG": 86, "LOC": 84, "MALWARE": 69, "GROUP": 49}

    return {
        "created_at": datetime.now().isoformat(),
        "environment": get_environment_info(),
        "config": {
            "n_examples": n,
            "seeds": seeds,
            "context": "host sentence + 1 sentence before/after (bounds approximated on punctuation)",
        },
        "models": models,
        "examples_by_category": examples_by_category,
        "breakdown_check": breakdown_check,
        "confusion_examples": confusion_examples,
        "spurious_origin": spurious_origin,
        "divergent": divergent,
        "casing": casing,
        "multitoken": multitoken,
        "boundary_punctuation": boundary_punctuation,
        "cyber_vs_context": {"per_model": cyber_context, "paper_reference": paper_reference},
    }


# ---------------------------------------------------------------------------
# Rendering helpers shared by the Markdown report and notebook 02
# ---------------------------------------------------------------------------


def example_to_markdown(ex: dict) -> str:
    """Render one example of a single category as Markdown, with context and diagnostic."""
    head = []
    if ex["gold_text"] is not None:
        head.append(f"gold **{ex['gold_type']}** \"{ex['gold_text']}\" {ex['gold_span']}")
    if ex["pred_text"] is not None:
        head.append(f"pred **{ex['pred_type']}** \"{ex['pred_text']}\" {ex['pred_span']}")
    lines = [
        f"- **doc {ex['document_id']}**: " + " · ".join(head),
        f"  - _{ex['diagnostic']}_",
        f"  - context: {ex['context']}",
    ]
    return "\n".join(lines)


def divergence_to_markdown(ex: dict) -> str:
    """Render one divergent case as Markdown, with the outcome of each model."""
    rb, sb = ex["roberta"], ex["securebert"]

    def _side(name, side):
        if side["pred_text"] is None:
            return f"{name}: {side['status']} (no prediction overlaps the gold entity)"
        return f"{name}: {side['status']} → {side['pred_type']} \"{side['pred_text']}\" {side['pred_span']}"

    return "\n".join(
        [
            f"- **doc {ex['document_id']}**: gold **{ex['gold_type']}** \"{ex['gold_text']}\" {ex['gold_span']}",
            f"  - {_side('RoBERTa', rb)}",
            f"  - {_side('SecureBERT', sb)}",
            f"  - context: {ex['context']}",
        ]
    )


def _casing_table(casing: dict, model_label: str) -> list[str]:
    c = casing[model_label]
    lines = [f"**{model_label}**: recall by casing (recognized with exact bounds and type):", ""]
    lines.append("| Scope | lower (recall) | cased (recall) |")
    lines.append("|---|---|---|")
    def _fmt(cell):
        r = "n/a" if cell["recall"] is None else f"{cell['recall']}%"
        return f"{r} ({cell['recognized']}/{cell['total']})"
    for scope, name in (("all", "all"), ("MALWARE", "MALWARE"), ("GROUP", "GROUP")):
        lo, ca = c[scope]["lower"], c[scope]["cased"]
        lines.append(f"| {name} | {_fmt(lo)} | {_fmt(ca)} |")
    return lines


def _multitoken_table(mt: dict, model_label: str) -> list[str]:
    m = mt[model_label]
    lines = [f"**{model_label}**: outcome of gold entities by number of words:", ""]
    lines.append("| Bucket | correct | type | boundary | missed | total |")
    lines.append("|---|---|---|---|---|---|")
    # Buckets count the words of the span, not its subtokens; the labels say so
    # for readers who only see the table
    for bucket, name in (("single", "one word"), ("multi", "multiple words")):
        p = m[bucket]["pct"]
        t = m[bucket]["total"]
        lines.append(
            f"| {name} | {p['correct']}% | {p['type']}% | {p['boundary']}% | {p['missed']}% | {t} |"
        )
    return lines


def build_markdown(analysis: dict) -> str:
    lines: list[str] = []
    a = lines.append
    a("# Qualitative error analysis on the test set")
    a("")
    a("Concrete examples behind the numbers of the final evaluation. All examples "
      "are taken from the raw predictions saved on the test set (no model "
      "reloaded), and the per-entity categorization matches the aggregate error "
      "breakdown, by construction and by a runtime check. The matrices and "
      "tables use the best seed of each model, the one selected on the dev "
      "set.")
    a("")
    a("Context markers: ⟦TYPE: …⟧ is the gold span, "
      "⟨TYPE: …⟩ is the predicted span. When they overlap (boundary error) "
      "both appear, nested.")
    a("")

    for label in analysis["models"]:
        seed = analysis["models"][label]["seed"]
        a(f"## {label} (best seed {seed})")
        a("")
        for cat in ERROR_CATEGORIES:
            exs = analysis["examples_by_category"][label][cat]
            a(f"### '{cat}' errors: {len(exs)} examples")
            a("")
            for ex in exs:
                a(example_to_markdown(ex))
            a("")

    a("## Targeted confusions (type errors between class pairs)")
    a("")
    for label in analysis["confusion_examples"]:
        a(f"### {label}")
        a("")
        for key, exs in analysis["confusion_examples"][label].items():
            g, p = key.split("_as_")
            a(f"**gold {g} → predicted {p}** ({len(exs)} examples):")
            a("")
            for ex in exs:
                a(example_to_markdown(ex))
            a("")

    a("## Origin of spurious predictions")
    a("")
    a("A prediction with no gold match in this schema can still land on a real "
      "entity of the original dataset, annotated with a class that the project "
      "excludes (TOOL, SECTOR, TIMEX...). Telling these apart from the 'true' "
      "spurious predictions is informative: they are entities that the model "
      "recognizes and the schema discards, rather than hallucinations.")
    a("")
    for label in analysis["spurious_origin"]:
        hist = analysis["spurious_origin"][label]["by_original_annotation"]
        a(f"**{label}**: spurious predictions by original annotation: "
          + ", ".join(f"{k}={v}" for k, v in hist.items()))
        a("")
        tool_ex = analysis["spurious_origin"][label]["examples_tool"]
        if tool_ex:
            a(f"Spurious predictions that hit a real TOOL ({len(tool_ex)}):")
            a("")
            for ex in tool_ex:
                a(example_to_markdown(ex))
            a("")

    a("## Divergent cases between RoBERTa and SecureBERT")
    a("")
    titles = {
        "securebert_right_roberta_wrong": "SecureBERT right, RoBERTa wrong",
        "roberta_right_securebert_wrong": "RoBERTa right, SecureBERT wrong",
        "both_wrong_differently": "Both wrong, in different ways",
    }
    for key, title in titles.items():
        exs = analysis["divergent"][key]
        a(f"### {title} ({len(exs)} examples)")
        a("")
        for ex in exs:
            a(divergence_to_markdown(ex))
        a("")

    a("## Effect of casing")
    a("")
    for label in analysis["casing"]:
        lines.extend(_casing_table(analysis["casing"], label))
        a("")

    a("## Outcome of gold entities by number of words")
    a("")
    for label in analysis["multitoken"]:
        lines.extend(_multitoken_table(analysis["multitoken"], label))
        a("")

    a("## Boundary errors due only to punctuation")
    a("")
    a("Boundary errors that differ from the overlapping gold only by a "
      "punctuation token at the edges: these are trivial errors, partly annotation "
      "noise (the gold absorbs a final period or a table separator and the "
      "model predicts the clean span). The total equals the official boundary "
      "count; the table separates this trivial share from the other boundary "
      "errors (errors on multi-word entities).")
    a("")
    a("| Model | total boundary | punctuation only | of which the punctuation is in the gold |")
    a("|---|---|---|---|")
    for label in analysis["boundary_punctuation"]:
        bp = analysis["boundary_punctuation"][label]
        a(f"| {label} | {bp['total_boundary']} | {bp['punct_only']} ({bp['punct_only_pct']}%) | {bp['gold_carries_punct']} |")
    a("")
    
    a("## Cyber-specific vs context classes")
    a("")
    a("Mean per-class F1 over the seeds, recomputed from the raw predictions, "
      "compared with the expectation from the literature (RoBERTa-base row, "
      "cyber-only setup).")
    a("")
    ref = analysis["cyber_vs_context"]["paper_reference"]
    a("| Class | RoBERTa-base | SecureBERT | Literature reference |")
    a("|---|---|---|---|")
    for c in TARGET_CLASSES:
        rb = analysis["cyber_vs_context"]["per_model"]["RoBERTa-base"]["per_class"][c]
        sb = analysis["cyber_vs_context"]["per_model"]["SecureBERT"]["per_class"][c]
        a(f"| {c} | {rb['mean']} ± {rb['std']} | {sb['mean']} ± {sb['std']} | {ref.get(c, '—')} |")
    a("")
    a("---")
    a("")
    a("To regenerate this document: `python -m src.evaluation.error_analysis`")
    a("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--n-examples", type=int, default=N_EXAMPLES)
    parser.add_argument("--json-out", type=Path, default=AGGREGATED_DIR / "error_analysis.json")
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "error_analysis.md")
    args = parser.parse_args()

    print("Building the error analysis (no model reloaded)...")
    analysis = build_analysis(args.seeds, args.n_examples)
    print("  Consistency check, per-entity ↔ official breakdown: OK.")

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print(f"  JSON  -> {args.json_out}")

    markdown = build_markdown(analysis)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(markdown)
    print(f"  Report -> {args.report}")


if __name__ == "__main__":
    main()