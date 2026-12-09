"""Correctness checks for the preprocessing pipeline.

1. Round trip: tokenize and align every document, rebuild the word-level
   labels from the chunks and compare them with the originals, on all splits.
2. Visual check: print subtoken, source word and aligned label side by side
   for one training document, to inspect how cyber terms are segmented.

Usage:
    python -m src.data.check_alignment --model roberta-base
    python -m src.data.check_alignment --model ehsanaghaei/SecureBERT
"""

import argparse

from transformers import AutoTokenizer

from src.data.loader import (
    SPLIT_FILES,
    Document,
    load_split_with_target_labels,
)
from src.data.preprocess import (
    load_label_mappings,
    tokenize_and_align_labels,
)


MAX_LENGTH = 512
STRIDE = 128


def round_trip_one_document(
    doc: Document,
    doc_idx: int,
    tokenizer,
    label2id: dict[str, int],
    id2label: dict[int, str],
    max_length: int,
    stride: int,
) -> tuple[bool, str]:
    """Run the round trip on one document; return (ok, first mismatch)."""
    words = [t.text for t in doc.tokens]
    original_labels = [t.target_label for t in doc.tokens]

    examples = {
        "document_id": [doc_idx],
        "tokens": [words],
        "labels": [original_labels],
    }
    tokenized = tokenize_and_align_labels(
        examples, tokenizer, label2id, max_length=max_length, stride=stride
    )

    # Each word takes the label of its first subtoken in the first chunk that
    # contains it
    recovered: list[str | None] = [None] * len(words)
    for chunk_labels, chunk_word_ids in zip(
        tokenized["labels"], tokenized["chunk_word_ids"]
    ):
        seen: set[int] = set()
        for pos, w_id in enumerate(chunk_word_ids):
            if w_id < 0 or w_id in seen:
                continue
            seen.add(w_id)
            if recovered[w_id] is not None:
                continue
            label_id = chunk_labels[pos]
            if label_id == -100:
                continue
            recovered[w_id] = id2label[label_id]

    for i, (orig, rec) in enumerate(zip(original_labels, recovered)):
        if rec is None:
            return False, f"word {i} ('{words[i]}') not covered by any chunk"
        if orig != rec:
            return False, (
                f"mismatch at word {i} ('{words[i]}'): "
                f"original={orig}, rebuilt={rec}"
            )

    return True, "ok"


def run_round_trip(model_name: str, max_length: int, stride: int) -> bool:
    """Run the round trip on every document of every split; True if all pass."""
    print(f"\n=== Round-trip test for {model_name} ===")
    label2id, id2label = load_label_mappings()
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)

    all_ok = True
    for split in SPLIT_FILES:
        documents = load_split_with_target_labels(split)
        failures: list[tuple[int, str]] = []
        for doc_idx, doc in enumerate(documents):
            ok, msg = round_trip_one_document(
                doc, doc_idx, tokenizer, label2id, id2label, max_length, stride
            )
            if not ok:
                failures.append((doc_idx, msg))

        if failures:
            all_ok = False
            print(f"  {split}: FAIL on {len(failures)}/{len(documents)} documents")
            for doc_idx, msg in failures[:3]:
                print(f"    - doc {doc_idx}: {msg}")
            if len(failures) > 3:
                print(f"    ... and {len(failures) - 3} more")
        else:
            print(f"  {split}: OK on all {len(documents)} documents")

    return all_ok


def show_alignment_sample(
    model_name: str,
    n_words: int = 60,
    max_length: int = MAX_LENGTH,
    stride: int = STRIDE,
) -> None:
    """Print subtoken, word index, aligned and original label for one document."""
    print(f"\n=== Alignment example for {model_name} ===")
    label2id, id2label = load_label_mappings()
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)

    documents = load_split_with_target_labels("train")
    doc = documents[5] if len(documents) > 5 else documents[0]
    words = [t.text for t in doc.tokens][:n_words]
    original_labels = [t.target_label for t in doc.tokens][:n_words]

    examples = {
        "document_id": [0],
        "tokens": [words],
        "labels": [original_labels],
    }
    tokenized = tokenize_and_align_labels(
        examples, tokenizer, label2id, max_length=max_length, stride=stride
    )

    input_ids = tokenized["input_ids"][0]
    aligned = tokenized["labels"][0]
    word_ids = tokenized["chunk_word_ids"][0]
    subtokens = tokenizer.convert_ids_to_tokens(input_ids)

    print(f"{'pos':>4} {'subtoken':<20} {'word':>4} {'aligned':<14} {'original':<14}")
    print("-" * 70)
    for pos, (tok, w_id, lab_id) in enumerate(zip(subtokens, word_ids, aligned)):
        if lab_id == -100:
            aligned_str = "-100"
            orig_str = ""
        else:
            aligned_str = id2label[lab_id]
            orig_str = original_labels[w_id] if w_id >= 0 else ""
        w_id_str = str(w_id) if w_id >= 0 else "."
        print(f"{pos:>4} {tok:<20} {w_id_str:>4} {aligned_str:<14} {orig_str:<14}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="roberta-base")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument(
        "--skip-sample",
        action="store_true",
        help="Skip the printed alignment example.",
    )
    args = parser.parse_args()

    ok = run_round_trip(args.model, args.max_length, args.stride)
    if not args.skip_sample:
        show_alignment_sample(args.model, max_length=args.max_length, stride=args.stride)

    if ok:
        print("\nRound-trip OK on all splits.")
    else:
        print("\nRound-trip FAILED. Investigate before going on.")


if __name__ == "__main__":
    main()