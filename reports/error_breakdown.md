# Error analysis on the test set

Entity-level confusion matrix and error breakdown of the two fine-tuned models and of the rule-based baseline. The matrices use the **best seed** of each model (the one selected on dev by F1 macro), because integer counts from a real model read better than fractional averages.

**How to read the matrix.** Rows are the predicted class, columns the gold class, on exact boundaries only. The diagonal holds the correct entities; off-diagonal cells are *type errors* (right boundaries, wrong class). The `unmatched gold` row holds the gold entities not found with exact boundaries (false negatives); the `unmatched pred.` column holds the predicted entities with no gold at exact boundaries (false positives).

**Do not read the two tables against each other.** The margin row and column of the matrix **also** include boundary errors, which the breakdown under each matrix counts in a category of their own (`boundary`). The two tables are therefore not comparable cell by cell: the margin column total equals the spurious predictions **plus** the boundary errors, and the margin row total the undetected gold entities **plus** the gold entities involved in a boundary error.

## RoBERTa-base

*Source: `outputs/predictions/roberta_seed1024_test.json` (best seed = 1024).*

Gold entities: 1195 · predicted: 1276 · correct (span+class): 909.

### Confusion matrix

| pred \ gold | MALWARE | GROUP | ORG | LOC | unmatched pred. |
|---|---|---|---|---|---|
| **MALWARE** | 336 | 37 | 0 | 0 | 127 |
| **GROUP** | 22 | 87 | 0 | 0 | 37 |
| **ORG** | 1 | 4 | 325 | 1 | 100 |
| **LOC** | 0 | 0 | 2 | 161 | 36 |
| **unmatched gold** | 62 | 85 | 45 | 27 | 0 |

### Error breakdown

| Category | Count | % errors |
|---|---|---|
| type | 67 | 13.27 |
| boundary | 78 | 15.45 |
| missed | 138 | 27.33 |
| spurious | 222 | 43.96 |
| **total errors** | 505 | 100.00 |

## SecureBERT

*Source: `outputs/predictions/securebert_seed42_test.json` (best seed = 42).*

Gold entities: 1195 · predicted: 1367 · correct (span+class): 910.

### Confusion matrix

| pred \ gold | MALWARE | GROUP | ORG | LOC | unmatched pred. |
|---|---|---|---|---|---|
| **MALWARE** | 320 | 15 | 3 | 0 | 166 |
| **GROUP** | 10 | 111 | 0 | 0 | 49 |
| **ORG** | 0 | 19 | 322 | 2 | 78 |
| **LOC** | 0 | 0 | 6 | 157 | 109 |
| **unmatched gold** | 91 | 68 | 41 | 30 | 0 |

### Error breakdown

| Category | Count | % errors |
|---|---|---|
| type | 55 | 9.75 |
| boundary | 194 | 34.40 |
| missed | 107 | 18.97 |
| spurious | 208 | 36.88 |
| **total errors** | 564 | 100.00 |

## Baseline (spaCy + gazetteer)

*Source: `outputs/runs/baseline_spacy_gaz/predictions_test.json` (system without seeds).*

Gold entities: 1195 · predicted: 1428 · correct (span+class): 537.

### Confusion matrix

| pred \ gold | MALWARE | GROUP | ORG | LOC | unmatched pred. |
|---|---|---|---|---|---|
| **MALWARE** | 265 | 0 | 0 | 0 | 53 |
| **GROUP** | 0 | 31 | 0 | 0 | 12 |
| **ORG** | 25 | 32 | 139 | 1 | 713 |
| **LOC** | 0 | 0 | 3 | 102 | 52 |
| **unmatched gold** | 131 | 150 | 230 | 86 | 0 |

### Error breakdown

| Category | Count | % errors |
|---|---|---|
| type | 61 | 4.43 |
| boundary | 108 | 7.84 |
| missed | 486 | 35.29 |
| spurious | 722 | 52.43 |
| **total errors** | 1377 | 100.00 |

## Error profile averaged over the seeds (fine-tuned models only)

Percentages of all errors, mean ± standard deviation over the five seeds. It checks that the profile differences between the two models do not depend on the single seed shown in the matrices above.

| Category | RoBERTa-base | SecureBERT |
|---|---|---|
| type | 14.66 ± 2.77 | 10.35 ± 2.60 |
| boundary | 14.02 ± 1.24 | 36.39 ± 3.20 |
| missed | 27.13 ± 2.81 | 20.72 ± 2.76 |
| spurious | 44.19 ± 0.73 | 32.54 ± 3.92 |

---

To regenerate this document: `python -m src.evaluation.confusion`
