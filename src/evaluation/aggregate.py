"""Merge chunk-level predictions into word-level predictions per document.

With the sliding window a word can appear in several overlapping chunks.
Its logits are averaged before the argmax: unlike a majority vote on the
predicted classes, the mean keeps the confidence and is steadier near chunk
edges, where one chunk lacks left or right context. Only the first subtoken
of each word contributes, as in the training alignment.
"""

import numpy as np


def aggregate_chunk_predictions(
    logits_per_chunk: list[np.ndarray],
    word_ids_per_chunk: list[list[int]],
    num_words_in_document: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average overlapping chunk logits into word-level predictions.

    Only the first subtoken of each word contributes, once per chunk, as in
    the training alignment; special tokens (word id -1) are skipped.

    Returns:
        (predictions, mean_logits, counts), with shapes (num_words,),
        (num_words, num_labels) and (num_words,). counts[i] is the number of
        chunks covering word i.
    """
    if len(logits_per_chunk) == 0:
        raise ValueError("logits_per_chunk is empty: nothing to aggregate.")

    num_labels = logits_per_chunk[0].shape[-1]
    summed_logits = np.zeros((num_words_in_document, num_labels), dtype=np.float64)
    counts = np.zeros(num_words_in_document, dtype=np.int64)

    for logits, word_ids in zip(logits_per_chunk, word_ids_per_chunk):
        # A word spans one position per subtoken; only its first one counts
        seen_words: set[int] = set()
        for pos, w_id in enumerate(word_ids):
            if w_id < 0:
                continue
            if w_id in seen_words:
                continue
            seen_words.add(w_id)
            summed_logits[w_id] += logits[pos]
            counts[w_id] += 1

    # Every word falls in at least one chunk; clamping only avoids a division
    # by zero, and callers can inspect `counts` to detect an uncovered word
    counts_safe = np.maximum(counts, 1)
    mean_logits = summed_logits / counts_safe[:, None]
    predictions = mean_logits.argmax(axis=-1)

    return predictions, mean_logits, counts