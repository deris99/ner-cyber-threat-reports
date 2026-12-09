# Final results on the test set

Strict entity-level evaluation (micro-F1, IOB2 scheme) on the test set, never used for selection. For the fine-tuned models the values are mean ± sample standard deviation over the five seeds; the rule-based baseline has no seeds and reports a single value.

## Global metrics

| Metric | RoBERTa-base | SecureBERT | Baseline |
|---|---|---|---|
| F1 micro | 74.36 ± 0.81 | 68.59 ± 1.97 | 40.95 |
| F1 macro | 71.70 ± 0.83 | 66.59 ± 1.91 | 44.15 |
| Precision micro | 72.00 ± 0.97 | 64.73 ± 1.67 | 37.61 |
| Recall micro | 76.89 ± 0.90 | 72.95 ± 2.46 | 44.94 |

## Metrics per class

### RoBERTa-base

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| MALWARE | 65.71 ± 1.52 | 82.00 ± 1.85 | 72.92 ± 0.30 | 421 |
| GROUP | 62.57 ± 4.06 | 36.71 ± 3.78 | 46.11 ± 2.79 | 213 |
| ORG | 78.64 ± 2.82 | 87.74 ± 1.42 | 82.92 ± 1.85 | 372 |
| LOC | 80.73 ± 1.38 | 89.42 ± 2.56 | 84.83 ± 1.27 | 189 |

### SecureBERT

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| MALWARE | 60.90 ± 3.10 | 75.87 ± 1.57 | 67.51 ± 1.78 | 421 |
| GROUP | 74.97 ± 7.30 | 43.57 ± 6.12 | 54.56 ± 3.19 | 213 |
| ORG | 70.74 ± 5.77 | 81.94 ± 5.17 | 75.92 ± 5.53 | 372 |
| LOC | 58.73 ± 0.65 | 81.90 ± 3.12 | 68.39 ± 1.20 | 189 |

### Baseline (spaCy + gazetteer)

System without seeds: a single value, without standard deviation.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| MALWARE | 83.33 | 62.95 | 71.72 | 421 |
| GROUP | 72.09 | 14.55 | 24.22 | 213 |
| ORG | 15.27 | 37.37 | 21.68 | 372 |
| LOC | 64.97 | 53.97 | 58.96 | 189 |

## Significance of the SecureBERT − RoBERTa difference

Confidence intervals at 95% for the F1 difference (**SecureBERT − RoBERTa-base**), estimated with a document-level bootstrap on 34 test documents (1000 resamples). The difference is in percentage points; a positive value means an advantage for SecureBERT. A difference is **significant** only if the interval does not contain zero.

| Metric | Observed Δ (pts) | CI 95% | Significant |
|---|---|---|---|
| F1 micro | -5.77 | [-12.32, -0.14] | yes |
| MALWARE | -5.41 | [-17.21, +4.48] | no |
| GROUP | +8.44 | [-5.67, +18.05] | no |
| ORG | -7.00 | [-12.52, -2.25] | yes |
| LOC | -16.44 | [-33.81, -7.18] | yes |

At 95% the differences are significant on: F1 micro, ORG, LOC. On the other metrics the interval contains zero and the difference cannot be told apart from sampling noise: on those metrics the data do not allow preferring one model over the other.

---

**Sources.** Per-seed metrics from `outputs/runs/<run>/metrics_test.json`; baseline from `outputs/runs/baseline_spacy_gaz/metrics.json`; confidence intervals from `outputs/aggregated/bootstrap_test.json`. Machine-readable aggregate in `outputs/aggregated/final_results.json`.

To regenerate this document: `python -m src.evaluation.final_results`.
