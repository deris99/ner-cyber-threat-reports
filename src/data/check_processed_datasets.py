"""Check the preprocessed datasets saved on disk before training.

`check_alignment.py` tests the tokenization function; this script tests the
saved `DatasetDict` artifacts that training actually reads, which may be
stale or built with other parameters. For every model and split it checks
document coverage, word coverage, the label round trip against the loader's
gold labels, and that no chunk exceeds max_length. It also compares the
chunk counts of the models: a large gap would mean the models see different
amounts of training data (Section 8.3 of the report).

Usage:
    python -m src.data.check_processed_datasets
    python -m src.data.check_processed_datasets --models roberta-base
"""

import argparse
import statistics

from datasets import Dataset, load_from_disk

from src.data.loader import SPLIT_FILES, load_split_with_target_labels
from src.data.preprocess import load_label_mappings
from src.utils.paths import PROCESSED_DIR


# Expected value, the same used by build_dataset.py
MAX_LENGTH = 512

DEFAULT_MODELS = ["roberta-base", "ehsanaghaei/SecureBERT"]


def _safe_name(model_name: str) -> str:
    """Same folder naming as `build_dataset.py` and `train.py`."""
    return model_name.replace("/", "__")


def _chunks_by_document(split_ds: Dataset) -> dict[int, list[int]]:
    """Group chunk row indices by source document_id.

    Reads the whole column at once, which is much faster than row access in
    Arrow and cheap at a few thousand chunks.
    """
    result: dict[int, list[int]] = {}
    for row_idx, doc_id in enumerate(split_ds["document_id"]):
        result.setdefault(int(doc_id), []).append(row_idx)
    return result


def _recover_word_labels(
    chunk_rows: list[int],
    labels_col: list[list[int]],
    word_ids_col: list[list[int]],
    n_words: int,
    id2label: dict[int, str],
) -> list[str | None]:
    """Rebuild a document's word-level labels from its saved chunks.

    Each word takes the first label other than -100 found in chunk order. A
    word left at None is not covered by any chunk, which the caller reports.
    """
    recovered: list[str | None] = [None] * n_words
    for row_idx in chunk_rows:
        chunk_labels = labels_col[row_idx]
        chunk_word_ids = word_ids_col[row_idx]
        for pos, w_id in enumerate(chunk_word_ids):
            if w_id < 0:
                continue
            if recovered[w_id] is not None:
                continue
            label_id = chunk_labels[pos]
            if label_id == -100:
                continue
            recovered[w_id] = id2label[int(label_id)]
    return recovered


def check_split(
    split: str,
    split_ds: Dataset,
    id2label: dict[int, str],
    max_length: int,
) -> dict:
    """Run all checks on one split and return their outcomes and statistics.

    `problems` holds one formatted message per failing document, with the
    first mismatch only; it is empty when everything passes.
    """
    documents = load_split_with_target_labels(split)
    n_docs = len(documents)

    labels_col: list[list[int]] = split_ds["labels"]
    word_ids_col: list[list[int]] = split_ds["chunk_word_ids"]
    lengths = [len(x) for x in split_ds["input_ids"]]

    chunks_by_doc = _chunks_by_document(split_ds)
    problems: list[str] = []

    # Check 1: document coverage
    expected_doc_ids = set(range(n_docs))
    found_doc_ids = set(chunks_by_doc.keys())
    coverage_docs_ok = expected_doc_ids == found_doc_ids
    if not coverage_docs_ok:
        missing = sorted(expected_doc_ids - found_doc_ids)
        extra = sorted(found_doc_ids - expected_doc_ids)
        problems.append(
            f"inconsistent document_id: missing={missing[:5]}, "
            f"unexpected={extra[:5]} (expected 0..{n_docs - 1})"
        )

    # Checks 2 and 3: word coverage and label round trip
    coverage_words_ok = True
    labels_ok = True
    for doc_id, doc in enumerate(documents):
        if doc_id not in chunks_by_doc:
            # Already reported by check 1
            coverage_words_ok = False
            continue

        gold = [t.target_label for t in doc.tokens]
        recovered = _recover_word_labels(
            chunks_by_doc[doc_id], labels_col, word_ids_col, len(gold), id2label
        )

        for word_idx, (gold_label, rec_label) in enumerate(zip(gold, recovered)):
            if rec_label is None:
                coverage_words_ok = False
                problems.append(
                    f"doc {doc_id}: word {word_idx} "
                    f"('{doc.tokens[word_idx].text}') not covered by any chunk"
                )
                break
            if gold_label != rec_label:
                labels_ok = False
                problems.append(
                    f"doc {doc_id}: word {word_idx} "
                    f"('{doc.tokens[word_idx].text}') gold={gold_label} "
                    f"rebuilt={rec_label}"
                )
                break

    # Check 4: maximum chunk length
    length_ok = max(lengths) <= max_length if lengths else False
    if not length_ok:
        problems.append(
            f"chunk longer than max_length: {max(lengths)} > {max_length}"
        )

    return {
        "split": split,
        "n_docs": n_docs,
        "n_chunks": len(split_ds),
        "chunks_per_doc": len(split_ds) / n_docs if n_docs else 0.0,
        "len_min": min(lengths) if lengths else 0,
        "len_median": int(statistics.median(lengths)) if lengths else 0,
        "len_max": max(lengths) if lengths else 0,
        "coverage_docs_ok": coverage_docs_ok,
        "coverage_words_ok": coverage_words_ok,
        "labels_ok": labels_ok,
        "length_ok": length_ok,
        "problems": problems,
    }


def check_model(model_name: str, max_length: int) -> dict[str, dict]:
    """Check every split of one model's dataset and print the summary table.

    Returns {split: stats} for the cross-model comparison.
    """
    processed_dir = PROCESSED_DIR / _safe_name(model_name)
    print(f"\n=== {model_name} ===")
    print(f"  dataset: {processed_dir}")

    if not processed_dir.exists():
        print(
            f"  [FAIL] folder not found. Build the dataset with:\n"
            f"         python -m src.data.build_dataset --model {model_name}"
        )
        return {}

    _, id2label = load_label_mappings()
    dataset = load_from_disk(str(processed_dir))

    stats_by_split: dict[str, dict] = {}
    print(
        f"\n  {'split':<6} {'#doc':>5} {'#chunk':>7} {'chunk/doc':>10} "
        f"{'len min':>8} {'len med':>8} {'len max':>8}  {'checks':<10}"
    )
    print("  " + "-" * 74)

    for split in SPLIT_FILES:
        if split not in dataset:
            print(f"  [FAIL] split '{split}' missing from the DatasetDict.")
            continue

        stats = check_split(split, dataset[split], id2label, max_length)
        stats_by_split[split] = stats

        all_ok = (
            stats["coverage_docs_ok"]
            and stats["coverage_words_ok"]
            and stats["labels_ok"]
            and stats["length_ok"]
        )
        print(
            f"  {split:<6} {stats['n_docs']:>5} {stats['n_chunks']:>7} "
            f"{stats['chunks_per_doc']:>10.1f} {stats['len_min']:>8} "
            f"{stats['len_median']:>8} {stats['len_max']:>8}  "
            f"{'OK' if all_ok else 'FAIL':<10}"
        )

    # Problems go after the table to keep it readable
    for split, stats in stats_by_split.items():
        if stats["problems"]:
            print(f"\n  Problems on split '{split}':")
            for msg in stats["problems"][:5]:
                print(f"    - {msg}")
            if len(stats["problems"]) > 5:
                print(f"    ... and {len(stats['problems']) - 5} more")

    return stats_by_split


def print_cross_model_comparison(all_stats: dict[str, dict[str, dict]]) -> None:
    """Compare the chunk counts of the models on each split.

    The first model is the reference. A difference within 1-2% means both
    models see about the same number of training examples, so the
    comparison is not affected by different amounts of training data.
    """
    model_names = list(all_stats.keys())
    if len(model_names) < 2:
        return

    reference = model_names[0]
    print(f"\n=== Chunk count comparison (reference: {reference}) ===\n")

    header = f"  {'split':<6}"
    for name in model_names:
        header += f" {name.split('/')[-1]:>22}"
    header += f" {'delta':>10}"
    print(header)
    print("  " + "-" * (6 + 23 * len(model_names) + 11))

    for split in SPLIT_FILES:
        if any(split not in all_stats[m] for m in model_names):
            continue
        row = f"  {split:<6}"
        counts = []
        for name in model_names:
            n = all_stats[name][split]["n_chunks"]
            counts.append(n)
            row += f" {n:>22d}"
        ref_count = counts[0]
        # With more than two models, delta compares the last one with the
        # reference
        delta_pct = (counts[-1] - ref_count) / ref_count * 100 if ref_count else 0.0
        row += f" {delta_pct:>+9.2f}%"
        print(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Models whose preprocessed dataset to check. "
        "The first one is the reference for the chunk count comparison.",
    )
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = parser.parse_args()

    all_stats: dict[str, dict[str, dict]] = {}
    for model_name in args.models:
        all_stats[model_name] = check_model(model_name, args.max_length)

    print_cross_model_comparison(all_stats)

    failed: list[str] = []
    for model_name, stats_by_split in all_stats.items():
        if not stats_by_split:
            failed.append(f"{model_name} (dataset missing or incomplete)")
            continue
        for split, stats in stats_by_split.items():
            if not (
                stats["coverage_docs_ok"]
                and stats["coverage_words_ok"]
                and stats["labels_ok"]
                and stats["length_ok"]
            ):
                failed.append(f"{model_name}/{split}")

    print()
    if failed:
        print(f"VERDICT: FAIL on {failed}. Investigate before training.")
    else:
        print(
            "VERDICT: all checks passed. The datasets on disk match the "
            "loader's gold labels and are ready for training."
        )


if __name__ == "__main__":
    main()