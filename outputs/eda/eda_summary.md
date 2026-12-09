# EDA Summary

Summary of the methodological decisions that came out of the exploratory analysis of the AnnoCTR dataset for Named Entity Recognition on four target classes: MALWARE, GROUP, ORG, LOC.

## Dataset composition

- Train: 70 documents, 148,940 tokens
- Dev:   16 documents, 54,657 tokens
- Test:  34 documents, 64,822 tokens

The split is temporal, not random: older documents in train, more recent ones in test, with every source vendor present in all splits. This choice of the original dataset simulates a realistic scenario in which the model is trained on past reports and used on new ones.

## Distribution of the target classes

| Class | Train | Dev | Test |
|---|---|---|---|
| MALWARE | 1034 | 214 | 421 |
| GROUP | 401 | 99 | 213 |
| ORG | 928 | 257 | 372 |
| LOC | 732 | 233 | 189 |

All four classes are present in all splits with substantial frequencies. The least represented class in train is GROUP (401 entities); the most represented is MALWARE (1034).

## Methodological decisions for preprocessing

### Length handling strategy: sliding window

Decision: `max_length = 512`, `stride = 128` for both tokenizers.

Rationale: the 95th percentile of the tokenized lengths exceeds 5900 subtokens in train and test, and 44000 in the dev set. 100% (or almost) of the documents exceed the 512 limit of the models. Plain truncation is not viable.

### Tokenizer equivalence

The two tokenizers (`roberta-base`, `ehsanaghaei/SecureBERT`) have the same vocabulary size (50265 for both) and produce mean lengths that differ by less than 1% on every split. These aggregate measures do not prove that the segmentations are equivalent, though: two vocabularies of the same size can contain different tokens, and a qualitative inspection shows local differences concentrated on domain terms. In practice, the closeness of the lengths allows building the preprocessing pipeline once and applying it to both models.

### Precedence policy in the loader (tokens with double annotation)

The analysis revealed tokens annotated at the same time in the general layer and in the cyber-specific layer:

- 13 occurrences in train: 10 on `GRU` and 2 on `FSB`, acronyms of Russian agencies that are both government organizations and threat actors, annotated ORG by the general layer and GROUP by the cyber layer; plus one case on LOC, `China Chopper`, where the general layer annotates `China` as a country and the cyber layer annotates the whole string as malware. This is not an annotation error: the two layers correctly read two different things in the same string.
- 9 occurrences in dev with double annotation ORG + MALWARE, all `NanoCore` (a Remote Access Trojan named after its original vendor).
- 0 conflicts in the test set.

Because of the cyber precedence, the ORG entities in train are 928 instead of 940 and the LOC entities 732 instead of 733. The counts per raw column are in `reports/diagnostics/sector_tool_measurement.json`.

Policy adopted in the loader: the cyber-specific annotation prevails, consistent with the focus of the project. The choice is documented in `src/data/loader.py`.

## Methodological limits

### Train/test entity overlap

| Class | % test occurrences seen in train |
|---|---|
| MALWARE | 45.6% |
| GROUP | 21.6% |
| ORG | **81.7%** |
| LOC | **85.2%** |

81-85% of the ORG and LOC occurrences in the test set are entities (case-insensitive surface form) that the model already sees in training. This limits the interpretation of the metrics: the aggregate metrics on ORG and LOC cannot be read as a measure of how well names not observed during fine-tuning are recognized. Quantifying the contribution of lexical memorization would require a separate evaluation of seen and unseen entities, which was not carried out.

GROUP, with only 21.6% overlap, is the most realistic class from the point of view of generalization: most of its occurrences in the test set are threat actors not seen during training. This is consistent with the temporal nature of the dataset split, which simulates an operational setting in which new malicious groups keep emerging.

Consequence for the evaluation: the per-class metrics should be read separately, not aggregated into a single global F1.

### Outlier document in the dev set

The document at index 15 of the dev set (a vendor report on the 2021 Kaseya supply-chain attack) has 23,865 words and 156,619 subtokens once tokenized (a word→subtoken ratio of 6.56x against a typical ratio of 1.2-1.4x).

The anomalous value comes from base64 strings, hex hashes and other raw technical indicators in the text, which BPE splits into many subtokens. The density of target entities in the document is 1.42 per 1000 words, against a dev set average of about 14 per 1000. The document contributes little to the signal but a lot to the number of chunks produced by the sliding window: the chunk counts per split and tokenizer are in `reports/diagnostics/chunk_counts.txt`.

## Files produced by the exploratory analysis

- `outputs/eda/eda_stats.json`: complete numerical statistics in structured form.
- `outputs/eda/eda_summary.md`: this document.
- `reports/figures/01_class_distribution.png`: distribution of the target classes in the three splits.
- `reports/figures/02_subtoken_lengths.png`: distribution of the lengths after tokenization (log scale), with a threshold line at 512 subtokens.
- `reports/figures/03_tokenizer_diff.png`: distribution of the tokenized length differences between the two tokenizers of the project.
