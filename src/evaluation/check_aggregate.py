"""Synthetic tests for the cross-chunk aggregation.

Small hand-checkable inputs with known chunk overlaps; the output of
`aggregate_chunk_predictions` must match the expected values exactly.

Usage:
    python -m src.evaluation.check_aggregate
"""

import numpy as np

from src.evaluation.aggregate import aggregate_chunk_predictions


def test_two_overlapping_chunks() -> None:
    """Six words, two chunks overlapping on words 2 and 3.

    Word 2 gets class 2 from one chunk and class 1 from the other with the
    same strength: the mean is [0, 2.5, 2.5] and argmax takes the first
    maximum, class 1. Word 3 averages to [2.5, 2.5, 0], so class 0.
    """
    # Chunk 1 covers words 0..3
    logits_chunk_1 = np.array(
        [
            [5.0, 0.0, 0.0],  # Word 0 -> class 0
            [0.0, 5.0, 0.0],  # Word 1 -> class 1
            [0.0, 0.0, 5.0],  # Word 2 -> class 2
            [5.0, 0.0, 0.0],  # Word 3 -> class 0
        ],
        dtype=np.float64,
    )
    word_ids_chunk_1 = [0, 1, 2, 3]

    # Chunk 2 covers words 2..5
    logits_chunk_2 = np.array(
        [
            [0.0, 5.0, 0.0],  # Word 2 -> class 1
            [0.0, 5.0, 0.0],  # Word 3 -> class 1
            [0.0, 0.0, 5.0],  # Word 4 -> class 2
            [5.0, 0.0, 0.0],  # Word 5 -> class 0
        ],
        dtype=np.float64,
    )
    word_ids_chunk_2 = [2, 3, 4, 5]

    predictions, mean_logits, counts = aggregate_chunk_predictions(
        logits_per_chunk=[logits_chunk_1, logits_chunk_2],
        word_ids_per_chunk=[word_ids_chunk_1, word_ids_chunk_2],
        num_words_in_document=6,
    )

    # Words 0, 1, 4, 5 are in one chunk; words 2, 3 in both
    expected_counts = np.array([1, 1, 2, 2, 1, 1])
    assert np.array_equal(counts, expected_counts), (
        f"expected counts {expected_counts}, got {counts}"
    )

    # Word 2: mean of [0,0,5] and [0,5,0] = [0, 2.5, 2.5] -> argmax = 1
    # Word 3: mean of [5,0,0] and [0,5,0] = [2.5, 2.5, 0] -> argmax = 0
    expected_predictions = np.array([0, 1, 1, 0, 2, 0])
    assert np.array_equal(predictions, expected_predictions), (
        f"expected predictions {expected_predictions}, got {predictions}"
    )

    expected_mean_word_2 = np.array([0.0, 2.5, 2.5])
    assert np.allclose(mean_logits[2], expected_mean_word_2), (
        f"expected mean for word 2: {expected_mean_word_2}, "
        f"got: {mean_logits[2]}"
    )

    # Word 3, where the tie goes to class 0
    expected_mean_word_3 = np.array([2.5, 2.5, 0.0])
    assert np.allclose(mean_logits[3], expected_mean_word_3), (
        f"expected mean for word 3: {expected_mean_word_3}, "
        f"got: {mean_logits[3]}"
    )

    print("test_two_overlapping_chunks OK")


def test_subtoken_continuation_ignored() -> None:
    """A word with three subtokens in one chunk: only the first one counts.

    The later subtokens are labeled -100 in training and must be ignored in
    aggregation too.
    """
    logits = np.array(
        [
            [10.0, 0.0],
            [0.0, 10.0],
            [0.0, 10.0],
        ],
        dtype=np.float64,
    )
    word_ids = [0, 0, 0]

    predictions, mean_logits, counts = aggregate_chunk_predictions(
        logits_per_chunk=[logits],
        word_ids_per_chunk=[word_ids],
        num_words_in_document=1,
    )

    assert counts[0] == 1, f"expected counts[0]=1, got {counts[0]}"
    assert predictions[0] == 0, f"expected prediction 0, got {predictions[0]}"
    assert np.allclose(mean_logits[0], [10.0, 0.0]), (
        f"expected mean logits [10, 0], got {mean_logits[0]}"
    )

    print("test_subtoken_continuation_ignored OK")


def test_special_tokens_skipped() -> None:
    """Special tokens have word_id -1 and must not enter the sum."""
    logits = np.array(
        [
            [99.0, 0.0],  # <s>
            [1.0, 0.0],  # Word 0
            [99.0, 0.0],  # </s>
        ],
        dtype=np.float64,
    )
    word_ids = [-1, 0, -1]

    _, mean_logits, counts = aggregate_chunk_predictions(
        logits_per_chunk=[logits],
        word_ids_per_chunk=[word_ids],
        num_words_in_document=1,
    )

    assert counts[0] == 1
    # Including the special tokens would pull the first logit towards 99.0
    assert np.allclose(mean_logits[0], [1.0, 0.0]), (
        f"expected logits [1, 0] (special tokens excluded), got {mean_logits[0]}"
    )

    print("test_special_tokens_skipped OK")


def main() -> None:
    test_two_overlapping_chunks()
    test_subtoken_continuation_ignored()
    test_special_tokens_skipped()
    print("\nAll synthetic tests passed.")


if __name__ == "__main__":
    main()