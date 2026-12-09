"""Baseline entity spans, conflict resolution and conversion to BIO.

No dependency on spaCy, the gazetteers or the dataset, so the conflict
policy lives in one place and is tested without loading models
(`check_baseline.py`). `start` and `end` are inclusive word indices, as in
seqeval's `get_entities`.
"""

from dataclasses import dataclass, field

# Span source: decides conflicts and is saved in the prediction dumps
SOURCE_GAZETTEER = "gazetteer"
SOURCE_SPACY = "spacy"


@dataclass(frozen=True)
class EntitySpan:
    """Predicted entity span on a tokenized document.

    `text` only makes the dumps readable and is excluded from equality: a
    span is identified by its indices, label and source.
    """

    start: int
    end: int
    label: str
    source: str
    text: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(
                f"Degenerate span: end ({self.end}) < start ({self.start})."
            )

    def token_range(self) -> range:
        """Return the word indices covered by the span, end included."""
        return range(self.start, self.end + 1)


def spans_overlap(a: EntitySpan, b: EntitySpan) -> bool:
    """Return True if the two spans share at least one word."""
    return a.start <= b.end and b.start <= a.end


def resolve_conflicts(
    gazetteer_spans: list[EntitySpan],
    spacy_spans: list[EntitySpan],
) -> tuple[list[EntitySpan], list[tuple[EntitySpan, EntitySpan]]]:
    """Merge the spans of the two recognizers; on any overlap the gazetteer wins.

    spaCy has never seen MALWARE or GROUP and tags unknown names such as
    "Lazarus Group" as ORG. The losing span is dropped whole, since BIO cannot
    encode overlaps and truncating it would create arbitrary boundaries. Each
    input list must be free of internal overlaps.

    Returns:
        (kept, conflicts); conflicts holds (dropped spaCy span, gazetteer span).
    """
    # Word -> covering gazetteer span, so the cost is linear in covered words
    occupied: dict[int, EntitySpan] = {}
    for span in gazetteer_spans:
        for index in span.token_range():
            occupied[index] = span

    kept: list[EntitySpan] = list(gazetteer_spans)
    conflicts: list[tuple[EntitySpan, EntitySpan]] = []

    for span in spacy_spans:
        winner = next(
            (occupied[i] for i in span.token_range() if i in occupied), None
        )
        if winner is None:
            kept.append(span)
        else:
            conflicts.append((span, winner))

    kept.sort(key=lambda s: (s.start, s.end))
    return kept, conflicts


def spans_to_bio(spans: list[EntitySpan], num_tokens: int) -> list[str]:
    """Convert non-overlapping spans to one BIO label per word.

    Same format as the transformer predictions. Overlaps raise an error;
    otherwise a conflict-resolution bug would only show up as a lower F1.
    """
    bio: list[str] = ["O"] * num_tokens

    for span in sorted(spans, key=lambda s: (s.start, s.end)):
        if span.start < 0 or span.end >= num_tokens:
            raise ValueError(
                f"Span ({span.start}, {span.end}) outside the "
                f"document (length {num_tokens})."
            )
        for index in span.token_range():
            if bio[index] != "O":
                raise ValueError(
                    f"Overlapping spans on word {index}: "
                    f"{bio[index]} is already assigned when {span} arrives."
                )
        bio[span.start] = f"B-{span.label}"
        for index in range(span.start + 1, span.end + 1):
            bio[index] = f"I-{span.label}"

    return bio