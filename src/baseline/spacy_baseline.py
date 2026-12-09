"""Non-transformer baseline for the four target classes.

ORG and LOC come from off-the-shelf spaCy `en_core_web_lg`, which already
knows these general NER classes; MALWARE and GROUP come from MITRE ATT&CK
gazetteers, since no general NER knows them. The baseline puts the F1 of the
fine-tuned models on a scale, class by class.

spaCy receives a `Doc` built on the dataset words, not on rebuilt text, so
spaCy tokens and gold words correspond one to one; the price is a
segmentation that differs from spaCy's training data.

Label mapping: ORG -> ORG, GPE and LOC -> LOC (checked on train and dev by
`analyze_spacy_mapping.py`). NORP -> LOC would recover many demonyms that
AnnoCTR tags as LOC, but choosing it from train and dev observations would be
fitting the data, the job of fine-tuning; the missed gain is measured in
Section 6 of `reports/baseline_metrics.md`. PRODUCT stays out because it
would compete with MALWARE.
"""
from dataclasses import dataclass, field

import spacy
from spacy.language import Language
from spacy.tokens import Doc

from src.baseline.gazetteer import GazetteerMatcher
from src.baseline.spans import SOURCE_SPACY, EntitySpan, resolve_conflicts, spans_to_bio
from src.data.loader import Document


SPACY_MODEL = "en_core_web_lg"

# spaCy labels not listed here are ignored
SPACY_LABEL_MAP: dict[str, str] = {
    "ORG": "ORG",
    "GPE": "LOC",
    "LOC": "LOC",
}

# NER and its encoder; `transformer` covers pipelines that use that name
# instead of `tok2vec`. The other components do not affect NER.
SPACY_PIPES_NEEDED = ("tok2vec", "transformer", "ner")


@dataclass
class BaselinePrediction:
    """Baseline output for one document.

    Besides the BIO sequence, keeps the diagnostics: spans with their source,
    raw spaCy label counts (unmapped ones included) and the spaCy spans
    dropped in favor of the gazetteer.
    """

    bio: list[str]
    spans: list[EntitySpan]
    spacy_label_counts: dict[str, int] = field(default_factory=dict)
    dropped_spacy_spans: list[tuple[EntitySpan, EntitySpan]] = field(
        default_factory=list
    )


def load_spacy_pipeline(model_name: str = SPACY_MODEL) -> Language:
    """Load the spaCy pipeline with only the components NER needs."""
    try:
        nlp = spacy.load(model_name)
    except OSError as error:
        raise OSError(
            f"spaCy model '{model_name}' is not installed. Install it with:\n"
            f"    python -m spacy download {model_name}\n"
            "(it is also pinned in environment.yml)"
        ) from error

    to_disable = [p for p in nlp.pipe_names if p not in SPACY_PIPES_NEEDED]
    if to_disable:
        nlp.select_pipes(disable=to_disable)

    # The limit applies to raw text, not to hand-built Docs; raised anyway
    # because one document has tens of thousands of words
    nlp.max_length = max(nlp.max_length, 5_000_000)
    return nlp


def spacy_model_metadata(nlp: Language) -> dict:
    """Return the loaded model's metadata for metrics.json.

    The model version matters as much as the library version:
    `en_core_web_lg` 3.7.0 and 3.8.0 give different results.
    """
    meta = nlp.meta
    return {
        "name": f"{meta.get('lang')}_{meta.get('name')}",
        "version": meta.get("version"),
        "spacy_version_requirement": meta.get("spacy_version"),
        "pipeline_declared": meta.get("pipeline"),
        "pipeline_active": nlp.pipe_names,
    }


# spaCy rejects empty or whitespace-only words (the dataset has spaces, tabs,
# \xa0), and dropping them would misalign the gold labels. A neutral character
# keeps token count and positions and is never tagged as an entity.
WHITESPACE_PLACEHOLDER = "_"


def build_doc(nlp: Language, tokens: list[str]) -> Doc:
    """Build a spaCy `Doc` on the dataset tokens.

    Whitespace-only tokens become WHITESPACE_PLACEHOLDER, so indices match the
    gold labels. The gazetteer works on the original tokens, where such tokens
    break the match window.
    """
    words = [t if t.strip() else WHITESPACE_PLACEHOLDER for t in tokens]
    return Doc(nlp.vocab, words=words)


def spacy_raw_spans(doc: Doc) -> list[tuple[int, int, str]]:
    """Return spaCy entities as (start, inclusive end, raw label).

    All labels are kept, unmapped ones included: the full inventory is a
    diagnostic, e.g. it shows which label spaCy gives to unlisted malware.
    """
    return [(ent.start, ent.end - 1, ent.label_) for ent in doc.ents]


def map_spacy_spans(
    raw_spans: list[tuple[int, int, str]],
    tokens: list[str],
) -> list[EntitySpan]:
    """Apply `SPACY_LABEL_MAP` to the raw spans, dropping unmapped labels."""
    spans: list[EntitySpan] = []
    for start, end, spacy_label in raw_spans:
        label = SPACY_LABEL_MAP.get(spacy_label)
        if label is None:
            continue
        spans.append(
            EntitySpan(
                start=start,
                end=end,
                label=label,
                source=SOURCE_SPACY,
                text=" ".join(tokens[start : end + 1]),
            )
        )
    return spans


class BaselineTagger:
    """Full baseline pipeline.

    Same evaluation interface as the fine-tuned models (tokenized document
    in, word-level BIO out), so both go through the same metric function.
    """

    def __init__(self, nlp: Language, matcher: GazetteerMatcher) -> None:
        self.nlp = nlp
        self.matcher = matcher

    @classmethod
    def from_paths(cls, spacy_model: str, gazetteer_dir) -> "BaselineTagger":
        return cls(
            nlp=load_spacy_pipeline(spacy_model),
            matcher=GazetteerMatcher.from_directory(gazetteer_dir),
        )

    def predict_document(self, tokens: list[str]) -> BaselinePrediction:
        """Run the baseline on one tokenized document."""
        doc = build_doc(self.nlp, tokens)
        doc = self.nlp(doc)

        raw = spacy_raw_spans(doc)
        label_counts: dict[str, int] = {}
        for _, _, spacy_label in raw:
            label_counts[spacy_label] = label_counts.get(spacy_label, 0) + 1

        spacy_spans = map_spacy_spans(raw, tokens)
        gazetteer_spans = self.matcher.find_spans(tokens)

        spans, conflicts = resolve_conflicts(gazetteer_spans, spacy_spans)
        bio = spans_to_bio(spans, len(tokens))

        return BaselinePrediction(
            bio=bio,
            spans=spans,
            spacy_label_counts=label_counts,
            dropped_spacy_spans=conflicts,
        )

    def predict_documents(
        self,
        documents: list[Document],
        verbose: bool = True,
    ) -> list[BaselinePrediction]:
        """Run the baseline on every document of a split.

        One document at a time: one document is far longer than the others,
        and batching would raise peak memory with no gain on a few dozen.
        """
        predictions: list[BaselinePrediction] = []
        for index, document in enumerate(documents):
            tokens = [t.text for t in document.tokens]
            predictions.append(self.predict_document(tokens))
            if verbose:
                print(
                    f"  document {index + 1}/{len(documents)} "
                    f"({len(tokens)} words) processed",
                    end="\r",
                    flush=True,
                )
        if verbose:
            print()
        return predictions