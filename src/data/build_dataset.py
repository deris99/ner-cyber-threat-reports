"""Build the tokenized Hugging Face DatasetDict used for training.

Loads the three BIO splits, applies tokenization and the sliding window of
`src/data/preprocess.py`, and saves the result with `save_to_disk`. One
dataset is built per model: the two tokenizers have vocabularies of the same
size but do not segment identically, so the chunk counts differ slightly.

Usage:
    python -m src.data.build_dataset --model roberta-base
    python -m src.data.build_dataset --model ehsanaghaei/SecureBERT
"""

import argparse
from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

from src.data.loader import SPLIT_FILES, load_split_with_target_labels
from src.data.preprocess import (
    documents_to_examples,
    load_label_mappings,
    tokenize_and_align_labels,
)
from src.utils.paths import PROCESSED_DIR


MAX_LENGTH = 512
STRIDE = 128


def _safe_name(model_name: str) -> str:
    """Turn a Hugging Face repo id into a folder name by replacing '/'."""
    return model_name.replace("/", "__")


def build_dataset(
    model_name: str,
    max_length: int,
    stride: int,
    map_batch_size: int = 8,
) -> DatasetDict:
    """Build the tokenized and aligned DatasetDict for one model.

    `map_batch_size` is small because each example is a whole document of
    thousands of words, and larger batches take a lot of RAM.
    """
    label2id, _ = load_label_mappings()
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)

    splits: dict[str, Dataset] = {}
    for split in SPLIT_FILES:
        documents = load_split_with_target_labels(split)
        examples = documents_to_examples(documents)
        raw_ds = Dataset.from_dict(examples)

        # The map returns more rows (chunks) than it receives (documents): this
        # needs batched=True and the removal of the document-level columns
        processed = raw_ds.map(
            lambda batch: tokenize_and_align_labels(
                batch, tokenizer, label2id, max_length=max_length, stride=stride
            ),
            batched=True,
            batch_size=map_batch_size,
            remove_columns=raw_ds.column_names,
            # The HF cache hashes the lambda and the tokenizer and can return
            # stale results after small code changes
            load_from_cache_file=False,
        )
        splits[split] = processed

        n_docs = len(raw_ds)
        n_chunks = len(processed)
        ratio = n_chunks / n_docs if n_docs else 0
        print(
            f"  {split:5s}: {n_docs:3d} documents -> {n_chunks:6d} chunks "
            f"({ratio:.1f} chunk/doc)"
        )

    return DatasetDict(splits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face model name (e.g. roberta-base, ehsanaghaei/SecureBERT).",
    )
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output folder (default: outputs/processed/<safe_model_name>).",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or (PROCESSED_DIR / _safe_name(args.model))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building dataset for {args.model}")
    print(f"  max_length = {args.max_length}, stride = {args.stride}")
    print(f"  output     -> {output_dir}")

    ds = build_dataset(
        args.model,
        max_length=args.max_length,
        stride=args.stride,
        map_batch_size=args.batch_size,
    )
    ds.save_to_disk(str(output_dir))

    print("\nDataset saved. Load it for training with:")
    print("    from datasets import load_from_disk")
    print(f"    ds = load_from_disk('{output_dir}')")


if __name__ == "__main__":
    main()