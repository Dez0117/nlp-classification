# Final Checklist

- [x] notebooks executed
  - `EDA.ipynb`
  - `baseline.ipynb`
  - `improvements.ipynb`
  - `hyperparam_tuning.ipynb`

- [x] metrics reproducible
  - README values are taken from notebook outputs or saved artifacts in `artifacts/`

- [x] no fabricated results
  - transformer fine-tuning metrics are not claimed because only dry-run was executed

- [x] no leakage in pipelines
  - fit-dependent text transforms are inside `Pipeline`
  - cross-validation uses the same pipeline objects, not prefit vectorizers

- [x] modern NLP models included
  - universal transformer CLI supports DistilBERT, BERT, RoBERTa, DeBERTa and optional Longformer

- [x] README updated
  - relative links only
  - reproducibility section added
  - limitations documented

- [x] limitations documented
  - no GPU fine-tuning artifact yet
  - tuning branch currently materialized for `LinearSVC`
  - GloVe artifact is a legacy quick run without full config logging
