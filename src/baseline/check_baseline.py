"""Checks on the baseline: synthetic tests and a manual check on a dev document.

The synthetic tests pin down normalization, leftmost-longest matching and
gazetteer precedence with hand-built inputs and explicit expected outputs.
They load neither spaCy nor the dataset. The `--example` mode compares gold
and predicted entities on one dev document, with the source of each span.

Usage:
    # Synthetic tests (no heavy dependencies)
    python -m src.baseline.check_baseline

    # One dev document (needs spaCy and the gazetteers)
    python -m src.baseline.check_baseline --example --doc-id 0
"""
import argparse

from seqeval.metrics.sequence_labeling import get_entities

from src.baseline.gazetteer import GazetteerMatcher, normalize_surface
from src.baseline.spacy_baseline import SPACY_MODEL, BaselineTagger
from src.baseline.spans import (
    SOURCE_GAZETTEER,
    SOURCE_SPACY,
    EntitySpan,
    resolve_conflicts,
    spans_to_bio,
)
from src.data.loader import load_split_with_target_labels
from src.utils.paths import GAZETTEERS_DIR


def _matcher() -> GazetteerMatcher:
    """Return a test matcher whose entries cover the test cases."""
    return GazetteerMatcher(
        {
            "MALWARE": ["Cobalt Strike", "Emotet"],
            "GROUP": ["Lazarus", "Lazarus Group", "FIN7", "APT-C-36"],
        }
    )


def test_normalization() -> None:
    """Normalization removes case and spacing only; hyphens and dots stay."""
    assert normalize_surface("Cobalt  Strike") == "cobaltstrike"
    assert normalize_surface("COBALTSTRIKE") == "cobaltstrike"
    assert normalize_surface(" APT-C-36 ") == "apt-c-36"
    print("test_normalization OK")


def test_longest_match_wins() -> None:
    """With "Lazarus" and "Lazarus Group" both listed, the longer match wins."""
    tokens = ["the", "Lazarus", "Group", "used"]
    spans = _matcher().find_spans(tokens)

    assert spans == [
        EntitySpan(start=1, end=2, label="GROUP", source=SOURCE_GAZETTEER)
    ], f"expected spans [(1,2,GROUP)], got {spans}"
    print("test_longest_match_wins OK")


def test_word_boundary_is_respected() -> None:
    """The token "LazarusGate" must not match the key "lazarus"."""
    spans = _matcher().find_spans(["The", "LazarusGate", "affair"])
    assert spans == [], f"expected no spans, got {spans}"

    # The isolated word must match, or a matcher that never finds anything
    # would pass too
    spans = _matcher().find_spans(["The", "Lazarus", "affair"])
    assert spans == [
        EntitySpan(start=1, end=1, label="GROUP", source=SOURCE_GAZETTEER)
    ], f"expected span [(1,1,GROUP)], got {spans}"
    print("test_word_boundary_is_respected OK")


def test_matching_is_insensitive_to_case_and_tokenization() -> None:
    """The name FIN7 must match as one token or two ("FIN", "7"), in any case.

    The dataset's original tokenization is unknown and cyber names are
    spelled differently across sources.
    """
    matcher = _matcher()

    spans = matcher.find_spans(["attributed", "to", "FIN", "7", "."])
    assert spans == [
        EntitySpan(start=2, end=3, label="GROUP", source=SOURCE_GAZETTEER)
    ], f"expected span [(2,3,GROUP)], got {spans}"

    spans = matcher.find_spans(["deployed", "COBALT", "strike", "beacons"])
    assert spans == [
        EntitySpan(start=1, end=2, label="MALWARE", source=SOURCE_GAZETTEER)
    ], f"expected span [(1,2,MALWARE)], got {spans}"
    print("test_matching_is_insensitive_to_case_and_tokenization OK")


def test_colliding_gazetteers_are_rejected() -> None:
    """A surface form listed in both gazetteers must make construction fail."""
    try:
        GazetteerMatcher({"MALWARE": ["Carbanak"], "GROUP": ["carbanak"]})
    except ValueError as error:
        assert "Carbanak" in str(error) or "carbanak" in str(error)
        print("test_colliding_gazetteers_are_rejected OK")
        return
    raise AssertionError("expected ValueError on the gazetteer collision")


def test_gazetteer_beats_spacy_on_overlap() -> None:
    """On overlap the gazetteer wins and the spaCy span is dropped whole.

    Covers exact overlap ("Lazarus Group" as ORG for spaCy, GROUP for the
    gazetteer), partial overlap and no overlap.
    """
    gazetteer_spans = [
        EntitySpan(1, 2, "GROUP", SOURCE_GAZETTEER),
        EntitySpan(6, 6, "MALWARE", SOURCE_GAZETTEER),
    ]
    spacy_spans = [
        EntitySpan(1, 2, "ORG", SOURCE_SPACY),  # Same span, dropped
        EntitySpan(5, 6, "ORG", SOURCE_SPACY),  # Partial overlap, dropped
        EntitySpan(9, 10, "LOC", SOURCE_SPACY),  # Disjoint, kept
    ]

    kept, conflicts = resolve_conflicts(gazetteer_spans, spacy_spans)

    assert kept == [
        EntitySpan(1, 2, "GROUP", SOURCE_GAZETTEER),
        EntitySpan(6, 6, "MALWARE", SOURCE_GAZETTEER),
        EntitySpan(9, 10, "LOC", SOURCE_SPACY),
    ], f"unexpected kept spans: {kept}"

    assert len(conflicts) == 2, f"expected 2 conflicts, got {len(conflicts)}"
    dropped_labels = sorted(d.label for d, _ in conflicts)
    winner_labels = sorted(w.label for _, w in conflicts)
    assert dropped_labels == ["ORG", "ORG"]
    assert winner_labels == ["GROUP", "MALWARE"]
    print("test_gazetteer_beats_spacy_on_overlap OK")


def test_spans_to_bio() -> None:
    """BIO conversion: B on the first word, I on the following ones, O elsewhere."""
    spans = [
        EntitySpan(1, 2, "GROUP", SOURCE_GAZETTEER),
        EntitySpan(4, 4, "LOC", SOURCE_SPACY),
    ]
    bio = spans_to_bio(spans, num_tokens=6)
    assert bio == ["O", "B-GROUP", "I-GROUP", "O", "B-LOC", "O"], bio
    print("test_spans_to_bio OK")


def test_spans_to_bio_rejects_overlap() -> None:
    """Overlapping input spans signal a conflict-resolution bug and must raise."""
    spans = [
        EntitySpan(1, 3, "ORG", SOURCE_SPACY),
        EntitySpan(2, 2, "LOC", SOURCE_SPACY),
    ]
    try:
        spans_to_bio(spans, num_tokens=5)
    except ValueError:
        print("test_spans_to_bio_rejects_overlap OK")
        return
    raise AssertionError("expected ValueError on overlapping spans")


def run_example(doc_id: int, spacy_model: str, max_entities: int) -> None:
    """Run the full baseline on one dev document and print gold vs predicted."""
    documents = load_split_with_target_labels("dev")
    if not 0 <= doc_id < len(documents):
        raise ValueError(
            f"doc_id {doc_id} out of range: the dev set has {len(documents)} documents."
        )

    document = documents[doc_id]
    tokens = [t.text for t in document.tokens]
    gold_bio = [t.target_label for t in document.tokens]

    print(f"Loading the baseline (spaCy: {spacy_model})...")
    tagger = BaselineTagger.from_paths(spacy_model, GAZETTEERS_DIR)
    print(
        f"Gazetteer: {len(tagger.matcher)} keys "
        f"({tagger.matcher.n_keys_by_label()})"
    )

    print(f"\nDev document {doc_id}: {len(tokens)} words")
    prediction = tagger.predict_document(tokens)

    gold_entities = get_entities(gold_bio)
    predicted_entities = get_entities(prediction.bio)
    gold_set = {(label, s, e) for label, s, e in gold_entities}
    predicted_set = {(label, s, e) for label, s, e in predicted_entities}

    source_by_span = {(s.start, s.end): s.source for s in prediction.spans}

    print(f"\nGold entities: {len(gold_entities)}, predicted: {len(predicted_entities)}")
    print(f"Exact matches (span + class): {len(gold_set & predicted_set)}")

    print(f"\n--- First {max_entities} predicted entities ---")
    print(f"{'span':>12} {'class':<9} {'source':<10} {'outcome':<10} text")
    for label, start, end in predicted_entities[:max_entities]:
        outcome = "match" if (label, start, end) in gold_set else "spurious"
        source = source_by_span.get((start, end), "?")
        text = " ".join(tokens[start : end + 1])
        print(f"{f'{start}-{end}':>12} {label:<9} {source:<10} {outcome:<10} {text[:50]}")

    print(f"\n--- First {max_entities} gold entities not found ---")
    missed = [g for g in gold_entities if (g[0], g[1], g[2]) not in predicted_set]
    print(f"(missed: {len(missed)} of {len(gold_entities)})")
    for label, start, end in missed[:max_entities]:
        text = " ".join(tokens[start : end + 1])
        print(f"{f'{start}-{end}':>12} {label:<9} {'':<10} {'miss':<10} {text[:50]}")

    print(f"\nConflicts resolved in favor of the gazetteer: {len(prediction.dropped_spacy_spans)}")
    for dropped, winner in prediction.dropped_spacy_spans[:max_entities]:
        print(
            f"  spaCy {dropped.label} '{dropped.text}' "
            f"-> gazetteer {winner.label} '{winner.text}'"
        )

    print("\nRaw spaCy labels on this document:")
    for label, count in sorted(
        prediction.spacy_label_counts.items(), key=lambda kv: -kv[1]
    ):
        used = " (mapped)" if label in ("ORG", "GPE", "LOC") else ""
        print(f"  {label:<12} {count:>5}{used}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example",
        action="store_true",
        help="Run the baseline on a real dev document instead of the "
        "synthetic tests.",
    )
    parser.add_argument("--doc-id", type=int, default=0)
    parser.add_argument("--spacy-model", default=SPACY_MODEL)
    parser.add_argument("--max-entities", type=int, default=15)
    args = parser.parse_args()

    if args.example:
        run_example(args.doc_id, args.spacy_model, args.max_entities)
        return

    test_normalization()
    test_longest_match_wins()
    test_word_boundary_is_respected()
    test_matching_is_insensitive_to_case_and_tokenization()
    test_colliding_gazetteers_are_rejected()
    test_gazetteer_beats_spacy_on_overlap()
    test_spans_to_bio()
    test_spans_to_bio_rejects_overlap()
    print("\nAll synthetic tests passed.")


if __name__ == "__main__":
    main()