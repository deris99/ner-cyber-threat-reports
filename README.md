# NER on Cyber Threat Reports: RoBERTa-base vs SecureBERT

Named Entity Recognition for Cyber Threat Intelligence reports, built on the
[AnnoCTR](https://github.com/boschresearch/anno-ctr-lrec-coling-2024) dataset.
The task is framed as token classification with a BIO scheme over four classes
(**MALWARE**, **GROUP**, **ORG**, **LOC**) and evaluated at entity level in
strict mode (span and class must both match exactly).

The experimental question is whether a model pretrained on cybersecurity text
(`ehsanaghaei/SecureBERT`) has an advantage over a general-purpose one
(`roberta-base`) with the same dataset, split, classes, hyperparameters and
seeds. Both are trained with 5 seeds; results are reported as mean ± standard
deviation, and the differences come with bootstrap confidence intervals.

A non-transformer baseline (spaCy + MITRE ATT&CK gazetteers) gives a lower
reference point for the numbers of the two models.

An additional experiment, run after the error analysis, trains both models
again for 16 epochs instead of 8 (Section 11.4 of the report). Its runs are
the folders `outputs/runs/*_e16`; it does not replace the main comparison.

The report of the project is `report.pdf`, in this folder. When this README or
the notebooks refer to "Section X.Y of the report", they mean that file.

---

## 1. What this folder contains, and what it does not

| Included | Notes |
|---|---|
| The report (`report.pdf`) | method, results and their discussion |
| Full source code (`src/`) | everything needed to reproduce the pipeline |
| Metrics of every run (`outputs/runs/*/metrics*.json`) | dev and test: the 10 runs of the main comparison, the 10 runs of the 16-epoch experiment (`*_e16`) and 3 exploration runs |
| Word-level test predictions (`outputs/predictions/`) | 20 files, one per run |
| Dev predictions and aggregated results | `outputs/runs/*/predictions_dev.json`, `outputs/aggregated/` |
| Reports and figures (`reports/`) | final tables, comparison, error analysis |
| Diagnostic outputs (`reports/diagnostics/`) | the outputs of the scripts that do not run on this folder, see §5 |
| Notebooks with saved outputs (`notebooks/`) | readable without running them |
| Versioned gazetteers (`data/gazetteers/`) | with `provenance.json`: commit and date of the source. License in §9 |

| Not included | Why, and how to get it |
|---|---|
| The original AnnoCTR files | its own license, and its size. See §3 and §9 |
| The model checkpoints (`checkpoint-*/`) | about 10 GB. They are rebuilt with `train.py` and `run_budget16.sh` (§6) |
| The tokenized datasets (`outputs/processed/`) | rebuilt in a few seconds with `build_dataset.py` |

The checkpoints are missing, but the evaluation does not need them. The
word-level predictions were saved once, and all the downstream tools (final
metrics, bootstrap, confusion matrix, error analysis) read them. §5 lists
what can be checked right away.

The prediction files contain the tokens and the gold labels of the four
target classes for the dev and test documents. The original AnnoCTR files
are still needed to rebuild the datasets and for the analyses that read the
other annotation layers.

---

## 2. Environment

```bash
conda env create -f environment.yml
conda activate progetto-nlp
python -c "import torch; print(torch.cuda.is_available())"
```

The last command must print `True` to retrain; the evaluation alone does not
need the GPU.

The baseline needs the spaCy model `en_core_web_lg`, which `environment.yml`
already installs from the official 3.8.0 release. Pinning it there, instead of
documenting a separate download, makes the model version reproducible too, and
that version shapes the baseline results as much as the library does. If the
environment was created another way, the equivalent command is:

```bash
python -m spacy download en_core_web_lg
```

All the commands in this document must be run **from the root of this
folder**: `PROJECT_ROOT` is computed from the location of
`src/utils/paths.py`, so the directory the command runs from decides which
copy of `src` is imported, and therefore which folder becomes the project
root.

> **Note on timing.** The first command of a session can take several tens of
> seconds before printing anything: `seqeval` imports `scikit-learn`, which
> imports `scipy`, whose first import with a cold cache is slow. It is not
> stuck; this is normal.

---

## 3. Dataset

AnnoCTR must be downloaded separately into `data/`:

```bash
cd data
git clone https://github.com/boschresearch/anno-ctr-lrec-coling-2024.git
cd ..
```

The project uses the version at commit `d510b694` (12 April 2024). To
reproduce it exactly:

```bash
git -C data/anno-ctr-lrec-coling-2024 \
    checkout d510b6949e1938d47c93a43eedd562dc538439dc
```

The files used by the project are the three BIO splits in
`data/anno-ctr-lrec-coling-2024/AnnoCTR/ner_bio/` (`train.bio`, `dev.bio`,
`test.bio`).

The project uses only the part of the dataset that is also annotated with the
cyber-specific layer (70 train, 16 dev and 34 test documents) and keeps the
official split, which is **temporal**: the oldest documents in train, the most
recent in test. Of the six annotation layers of the BIO format, column 1 (for
ORG and LOC) and column 4 (for MALWARE and GROUP) are used; everything else is
remapped to `O`.

---

## 4. Structure

```
.
├── configs/labels.json          # the 9 BIO labels of the project
├── data/gazetteers/             # MITRE ATT&CK dictionaries, provenance, license
├── notebooks/
│   ├── 01_eda.ipynb             # exploratory analysis
│   └── 02_error_analysis.ipynb  # qualitative error analysis
├── outputs/
│   ├── aggregated/              # multi-seed aggregates, bootstrap, confusions
│   ├── baseline/                # evidence on the spaCy label mapping
│   ├── eda/                     # EDA statistics and summary
│   ├── predictions/             # word-level test predictions, per run
│   └── runs/                    # one folder per run, with metrics and dev predictions
├── report.pdf                   # the report of the project
├── run_budget16.sh              # the 10 runs of the 16-epoch experiment (§6, step 8)
├── reports/
│   ├── figures/                 # the 8 figures of the report
│   └── diagnostics/             # outputs of the scripts that cannot run here (§5)
└── src/
    ├── baseline/                # spaCy + gazetteers
    ├── data/                    # BIO parsing, preprocessing, dataset construction
    ├── evaluation/              # metrics, aggregation, bootstrap, error analysis
    ├── training/                # training loop and checkpoint diagnostics
    └── utils/                   # paths, seeds, environment information
```

---

## 5. Checkable right away, without dataset or GPU

These commands work on this folder as it is. They are the quickest way to
check that the numbers in the reports are the ones the code actually produces.

**Synthetic tests** on the two most delicate parts of the pipeline, the
aggregation of the predictions across overlapping chunks and the combination
rules of the baseline:

```bash
python -m src.evaluation.check_aggregate
python -m src.baseline.check_baseline
```

**Recomputing the final tables** from the saved predictions:

```bash
# Bootstrap confidence intervals on the difference between the two models
python -m src.evaluation.bootstrap

# Entity-level confusion matrix and error breakdown
python -m src.evaluation.confusion

# Final results table on the test set
python -m src.evaluation.final_results

# Figures of the results and of the error analysis (04-07)
python -m src.evaluation.figures

# Multi-seed aggregation on the dev set, from the metrics.json of the runs
python -m src.evaluation.aggregate_seeds \
    --run-prefix roberta_seed --seeds 42 123 456 789 1024 \
    --model-label roberta-base \
    --output outputs/aggregated/roberta_dev.json

# Dev comparison between the two models
python -m src.evaluation.compare_models \
    --baseline outputs/aggregated/roberta_dev.json \
    --candidate outputs/aggregated/securebert_dev.json
```

`bootstrap.py` runs its own consistency check before working: it recomputes
the F1 of every seed with the internal extractor and compares it with the one
recorded by `seqeval` in `metrics_test.json`. If they diverged, it would stop.

**Per-document diagnostics** on the dev predictions, to see whether the errors
are spread out or concentrated in a few reports:

```bash
python -m src.evaluation.inspect_dev_errors \
    --predictions outputs/runs/roberta_seed42/predictions_dev.json
```

**Continuation labels and merge rule** (Sections 10.4 and 12 of the report):
counts the `I-` labels predicted by each run and the multi-word entities
recognized exactly, and recomputes the F1 scores after merging adjacent
fragments of the same class. The output is also saved to
`reports/diagnostics/continuation_labels.txt`.

```bash
python -m src.evaluation.continuation_labels
```

**Training budget, 8 against 16 epochs** (Section 11.4 of the report):
compares the main runs with those of the 16-epoch experiment on dev and test,
with the bootstrap intervals of three differences, the continuation labels,
the multi-word entities and the figure of the dev macro-F1 per epoch
(`reports/figures/08_training_budget.png`). Before reporting, it checks that
the 8-epoch numbers it recomputes match `roberta_dev.json`,
`securebert_dev.json`, the `metrics_test.json` files and `bootstrap_test.json`.
The output is also saved to `reports/diagnostics/training_budget.txt` and
`outputs/aggregated/training_budget.json`.

```bash
python -m src.evaluation.training_budget
```

### Scripts that do not run on this folder as it is

They are all in `src/`, so that the method can be read, but running them
needs something that is not in the submission. Where their output supports a
number in the report, **the output is kept**, in `reports/diagnostics/` or
where stated next to the script, so that it can be checked without running
anything.

*They need the raw dataset* (§3):

- `src.baseline.run_baseline`: rereads the documents to evaluate the baseline;
- `src.evaluation.error_analysis`: rereads the original columns of the BIO
  format to tell apart the spurious predictions that fall on real AnnoCTR
  entities excluded from our schema (TOOL, SECTOR, TACTIC…);
- `src.baseline.check_baseline --example`: the `--example` branch loads a dev
  document. The synthetic tests, without that flag, always run;
- `src.baseline.analyze_spacy_mapping`: empirical check of the `ORG → ORG`
  and `GPE + LOC → LOC` mapping used by the baseline, measured on train and
  dev. It gives the shares of gold entities whose exact span gets from spaCy a
  label mapped to the right class. Output in
  `outputs/baseline/spacy_mapping_evidence.json`, reported in Section 6 of
  `reports/baseline_metrics.md`;
- `src.evaluation.inspect_vendor_errors`: aggregates the dev errors by the
  vendor of each document, inferred from the raw text files. Output in
  `vendor_breakdown_dev_seed42.txt`;
- `src.data.check_alignment`: round-trip test of the word/subtoken alignment
  on the three splits. Output in `round_trip_roberta.txt` and
  `round_trip_securebert.txt`.

*They need the checkpoints* (§6, step 3). These are two of the diagnostics of
Appendix A.2 of the report, which document how `save_pretrained` handles the
LayerNorm tensors in `transformers 5.5.4`:

- `src.training.check_checkpoint` and `src.training.check_best_model_reload`:
  run on the trained checkpoints, they check that reloading with
  `from_pretrained` returns the stored tensors, count the tensors saved with
  the legacy LayerNorm names, and measure how the Trainer restores the best
  checkpoint at the end of training. `layernorm_naming_probe.txt` is the
  output of a related probe, separate and not included in the submission: it
  loads each base model, saves it with `save_pretrained` and counts the legacy
  keys in memory and in the saved file.

*They need the checkpoints, the raw dataset and the tokenized datasets*
(§6, steps 2 and 3):

- `src.evaluation.evaluate_test`: evaluates the checkpoints on the test set
  and writes the word-level predictions to `outputs/predictions/` (§6, step 6);
- `src.evaluation.reevaluate_run`: the third diagnostic of Appendix A.2. It
  reloads each checkpoint with `from_pretrained` and compares the metrics with
  the recorded ones. Output in `checkpoint_reeval_all_runs.txt`.

*It needs the raw dataset and the tokenized datasets* (§6, step 2):

- `src.data.check_processed_datasets`: compares the datasets on disk with the
  labels produced by the loader and counts the chunks per split and per
  tokenizer, i.e. the numbers of Section 8.3 of the report. Output in
  `chunk_counts.txt`.

Two files in `reports/diagnostics/` come from checks that are not in `src/`:
`layernorm_naming_probe.txt` (see above) and `sector_tool_measurement.json`,
an ad hoc count on the BIO files whose method is described in the file itself.

### Notebooks

Both notebooks come **with their outputs saved**, so they can be read without
running them. `01_eda.ipynb` needs the raw dataset to be run again;
`02_error_analysis.ipynb` recomputes nothing: it loads
`outputs/aggregated/error_analysis.json` and comments on it.

---

## 6. Full reproduction

It needs the dataset (§3) and a GPU. The order matters.

**1. Exploratory analysis.** Run `notebooks/01_eda.ipynb`. It produces
`outputs/eda/eda_stats.json`, `outputs/eda/eda_summary.md` and the figures in
`reports/figures/`. This is where the length handling strategy is decided: the
95th percentile of the tokenized lengths is far above the limit of 512
subtokens, so truncation is ruled out and a sliding window is used.

**2. Building the tokenized datasets**, one per model:

```bash
python -m src.data.build_dataset --model roberta-base
python -m src.data.build_dataset --model ehsanaghaei/SecureBERT
```

Applies tokenization, word/subtoken alignment (only the first subtoken gets
the label, the others `-100`) and a sliding window with `max_length=512`,
`stride=128`. Saves to `outputs/processed/`. The consistency check of the
resulting datasets is `python -m src.data.check_processed_datasets`.

**3. Training**, 5 seeds per model. About 7-8 minutes per run on an RTX 4060
Laptop, so about an hour and a quarter in total for the 10 runs.

```bash
for s in 42 123 456 789 1024; do
    python -m src.training.train --model-name roberta-base --seed $s
done

for s in 42 123 456 789 1024; do
    python -m src.training.train --model-name ehsanaghaei/SecureBERT --seed $s
done
```

Hyperparameters (identical for the two models, which is the condition of the
comparison): learning rate 2e-5, batch size 8 with gradient accumulation 2
(effective 16), 8 epochs, weight decay 0.01, warmup ratio 0.1. The best
checkpoint is chosen on the **dev set** by entity-level F1.

**4. Multi-seed aggregation on the dev set** and choice of the representative
of each model:

```bash
python -m src.evaluation.aggregate_seeds \
    --run-prefix roberta_seed --seeds 42 123 456 789 1024 \
    --model-label roberta-base \
    --output outputs/aggregated/roberta_dev.json

python -m src.evaluation.aggregate_seeds \
    --run-prefix securebert_seed --seeds 42 123 456 789 1024 \
    --model-label ehsanaghaei/SecureBERT \
    --output outputs/aggregated/securebert_dev.json

python -m src.evaluation.compare_models \
    --baseline outputs/aggregated/roberta_dev.json \
    --candidate outputs/aggregated/securebert_dev.json
```

The best seed is selected by macro F1 on the dev set, because the micro
average is dominated by the most frequent classes.

**5. Non-transformer baseline.** The gazetteers are already versioned in
`data/gazetteers/`; the rebuild command is given only for completeness, and it
pins the commit of the source because ATT&CK changes over time.

```bash
# Optional: rebuild the dictionaries from the source (needs network access)
python -m src.baseline.build_gazetteers \
    --ref ea1adfe1a68ca3dcfe2dd883180b8cf10a988824 --domains enterprise-attack

python -m src.baseline.run_baseline
```

**6. Evaluation on the test set.** The test set has not been touched up to
this point: every choice was made on the dev set.

```bash
python -m src.evaluation.evaluate_test --all
```

Evaluates the 10 checkpoints, saves the word-level predictions to
`outputs/predictions/` and the metrics to `outputs/runs/*/metrics_test.json`.

**7. Statistics and error analysis.** From here on no tool reloads a model:
everything reads the predictions of the previous step.

```bash
python -m src.evaluation.bootstrap        # 95% CI on the differences
python -m src.evaluation.confusion        # matrix and error breakdown
python -m src.evaluation.final_results    # final table
python -m src.evaluation.error_analysis   # examples per error category
python -m src.evaluation.figures          # figures 04-07 in reports/figures/
python -m src.evaluation.continuation_labels  # I- labels and merge rule
```

Finally `notebooks/02_error_analysis.ipynb`, which reads the JSON produced by
`src.evaluation.error_analysis` and comments on it.

**8. Additional experiment: 16 epochs** (Section 11.4 of the report). It
repeats step 3 with 16 epochs and nothing else changed, then evaluates the
10 new checkpoints on the test set and compares the two budgets.

```bash
bash run_budget16.sh --first-only   # SecureBERT seed 42 only, as a check
bash run_budget16.sh                # the other 9 runs
for r in outputs/runs/*_e16; do
    python -m src.evaluation.evaluate_test --run "$r"
done
python -m src.evaluation.training_budget
```

`run_budget16.sh` trains the runs one after the other, alternating the two
models, and skips those that already have a `metrics.json`, so it can be
relaunched after an interruption. Before each run it waits for the GPU to
cool below 55 °C. It keeps only the best checkpoint of each run, without the
optimizer state, and stops if less than 6 GB of disk are free. A run takes
about 16 minutes, the 10 runs about 3 hours. On the laptop used, the runs
were made with the GPU clock capped (`sudo nvidia-smi -lgc 0,1350`, reset
with `sudo nvidia-smi -rgc`) to avoid overheating: this changes the speed,
not the results.

---

## 7. Reproducibility notes

**Non-determinism exists.** Even with the same seed on the same machine, some
CUDA operations are not deterministic: two identical runs can differ by
fractions of a point, and the tie-break on the best checkpoint can fall on
different epochs when two epochs are almost equivalent. This is why the
project uses 5 seeds and reports mean ± standard deviation instead of a single
number. Retraining will not give back the numbers in these files to the
hundredth; re-evaluating the saved predictions will.

**The epoch exploration runs.** `outputs/runs/roberta_seed42_e4_initial`,
`_e6` and `_e8_prev` are the three trials that led to fixing 8 epochs. Only
their `metrics.json` is kept, plus, for the 4-epoch trial,
`dev_metrics_recomputed.json`, with the per-class metrics recomputed
afterwards from its checkpoint (Section 8.2 of the report). Two caveats: the
`best_checkpoint_path` field keeps the path from before the folders were
renamed, so it points to a directory that now holds another run; and the file
of the 4-epoch trial was truncated by a serialization error, then closed
syntactically and given an internal note stating what was lost.

**The 16-epoch runs.** They were produced with the code of this folder, so
their output files are as the code wrote them, in English. Their test
evaluation is a second evaluation of the test set, decided before looking at
their dev results (Section 11.4 of the report).

**Environment metadata.** One run (`roberta_seed42`) has the
`seqeval_version` field empty, because of a defect in the collection of the
versions that was fixed right after. The discrepancy is flagged in the reports
but does not affect the metrics: no computation uses it.

**Reference environment.** Python 3.11, PyTorch 2.6 with CUDA 12.4,
transformers 5.5, datasets 4.8, seqeval 1.2.2, spaCy 3.8 with `en_core_web_lg`
3.8.0. Exact versions in `environment.yml`. Hardware: NVIDIA RTX 4060 Laptop
(7.6 GiB of VRAM), observed peak allocated memory in training about 4.5 GiB.

**Translated outputs.** Outputs that cannot be regenerated from this folder
alone (the `metrics*.json` files of the main and exploration runs, which
would require the GPU or the model checkpoints, some files in `reports/diagnostics/`, and the headers of
the gazetteer files and `provenance.json`) were translated from the original
Italian by hand; their numbers and structure are unchanged.

---

## 8. Where the results are

| File | Content |
|---|---|
| `report.pdf` | the report, with the discussion of all the results |
| `reports/final_results.md` | final table on the test set, with confidence intervals |
| `reports/dev_comparison.md` | dev comparison between the two models, seed by seed |
| `reports/baseline_metrics.md` | rule-based baseline and gap to the fine-tuned models |
| `reports/error_breakdown.md` | confusion matrices and error breakdown |
| `reports/error_analysis.md` | concrete examples for each error category |
| `reports/diagnostics/training_budget.txt` | the 16-epoch experiment: dev, test, bootstrap, continuation labels |
| `reports/diagnostics/` | outputs of the diagnostics that do not run on this folder (§5) |
| `outputs/eda/eda_summary.md` | summary of the exploratory analysis and of the decisions it led to |

The same numbers in machine-readable form are in `outputs/aggregated/`.

---

## 9. Data licenses

**AnnoCTR.** The corpus is by Lange et al. (2024), *AnnoCTR: A Dataset for
Detecting and Linking Entities, Tactics, and Techniques in Cyber Threat
Reports*, LREC-COLING 2024, and is released under the
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license. The
original files are not included (§3), but some files of this folder contain
words and annotations taken from the corpus, in particular the word-level
predictions (`outputs/predictions/`, `outputs/runs/*/predictions_dev.json`),
which store the tokens and the gold labels, and the examples in the error
analysis and in the notebooks. In these files the annotations are modified:
only the labels of the four target classes are kept, and the other entity
types are mapped to `O`. These parts are redistributed under the same license,
CC BY-SA 4.0.

**MITRE ATT&CK.** The gazetteers in `data/gazetteers/` are lists of names and
aliases extracted from MITRE ATT&CK (repository and commit in
`provenance.json`). © 2026 The MITRE Corporation. This work is reproduced and
distributed with the permission of The MITRE Corporation. The full license,
copied from the same commit, is in `data/gazetteers/MITRE_ATTACK_LICENSE.txt`.