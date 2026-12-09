"""Subword tokenization and alignment of word-level labels.

Almost every CTI report exceeds the 512-subtoken limit of the RoBERTa-based
models, so documents are split with a sliding window into chunks of
`max_length` subtokens overlapping by `stride`. Only the first subtoken of
each word carries the BIO label; the others and the special tokens get -100.

Each chunk also records `document_id` and `chunk_word_ids` (the source word
of every position, -1 for special tokens), which evaluation uses to merge
predictions across overlapping chunks.
"""

import json
from pathlib import Path

from transformers import PreTrainedTokenizerBase

from src.data.loader import Document
from src.utils.paths import LABELS_JSON


def load_label_mappings(
    path: Path = LABELS_JSON,
) -> tuple[dict[str, int], dict[int, str]]:
    """Load the label2id and id2label mappings, with id2label keys cast to int."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    label2id: dict[str, int] = data["label2id"]
    id2label: dict[int, str] = {int(k): v for k, v in data["id2label"].items()}
    return label2id, id2label


def documents_to_examples(documents: list[Document]) -> dict[str, list]:
    """Convert documents to the columns expected by `Dataset.from_dict`.

    One row per document: `document_id` (index within the split), `tokens`
    (its words) and `labels` (its target BIO labels).
    """
    examples: dict[str, list] = {
        "document_id": [],
        "tokens": [],
        "labels": [],
    }
    for doc_idx, doc in enumerate(documents):
        examples["document_id"].append(doc_idx)
        examples["tokens"].append([t.text for t in doc.tokens])
        examples["labels"].append([t.target_label for t in doc.tokens])
    return examples


def tokenize_and_align_labels(
    examples: dict[str, list],
    tokenizer: PreTrainedTokenizerBase,
    label2id: dict[str, int],
    max_length: int = 512,
    stride: int = 128,
) -> dict[str, list]:
    """Tokenize whole documents with a sliding window and align their labels.

    Args:
        examples: batch with `tokens`, `labels` and `document_id`, one entry
            per document.
        tokenizer: RoBERTa-like tokenizer supporting `is_split_into_words`.

    Returns:
        `input_ids`, `attention_mask`, `labels`, `document_id` and
        `chunk_word_ids`, with one entry per chunk rather than per document.
    """
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        # The training data collator pads dynamically; padding here would
        # bring every chunk to max_length
        padding=False,
    )

    # Maps each chunk to the batch example, i.e. the document, it came from
    sample_mapping = tokenized.pop("overflow_to_sample_mapping")

    aligned_labels: list[list[int]] = []
    aligned_word_ids: list[list[int]] = []
    chunk_document_ids: list[int] = []

    for chunk_idx in range(len(tokenized["input_ids"])):
        sample_idx = sample_mapping[chunk_idx]
        word_ids = tokenized.word_ids(batch_index=chunk_idx)
        original_labels = examples["labels"][sample_idx]

        chunk_labels: list[int] = []
        # Special tokens get -1 instead of None so the column stays
        # serializable by HF Datasets (Arrow)
        chunk_word_ids: list[int] = []

        previous_word_idx: int | None = None
        for word_idx in word_ids:
            if word_idx is None:
                chunk_labels.append(-100)
                chunk_word_ids.append(-1)
            elif word_idx != previous_word_idx:
                # First subtoken of a word carries the label
                chunk_labels.append(label2id[original_labels[word_idx]])
                chunk_word_ids.append(word_idx)
            else:
                # Later subtokens are ignored by the loss but keep their word
                # id for the cross-chunk aggregation
                chunk_labels.append(-100)
                chunk_word_ids.append(word_idx)
            previous_word_idx = word_idx

        aligned_labels.append(chunk_labels)
        aligned_word_ids.append(chunk_word_ids)
        chunk_document_ids.append(examples["document_id"][sample_idx])

    tokenized["labels"] = aligned_labels
    tokenized["chunk_word_ids"] = aligned_word_ids
    tokenized["document_id"] = chunk_document_ids

    return tokenized