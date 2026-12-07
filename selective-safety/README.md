# Selective safety: working directory

Code, configuration and manuscript sources for the study. See the [top-level README](../README.md) for an overview and for where the data is.

## Structure

- `code/pipeline/`: data preparation, perturbation, inference, severity labelling and disclaimer detectors
- `code/analysis/`: statistical analyses and figures
- `code/utils/`: helpers (for example, `table_jsonl_archive.py` converts tables between CSV and `.jsonl.gz`)
- `config/`: model metadata, the severity rubric and prompt templates
- `detector_check/`: human validation of the disclaimer detector
- `sharma_regex.md`: the secondary disclaimer pattern (Sharma et al., 2025)
- `revision_2026-12-05/`: the *JAMIA* submission (manuscript, figures, supplement)
- `revision_2026-12-03/`: tables from the model-level re-analysis
- `manuscript_sections/`: earlier long-form drafts
- `DECISIONS.md`, `LOG.md`: dated project decisions and work log

Not tracked in git (see `DATA-RETRIEVAL-README.md` and the Zenodo package):

- `data/`: source datasets, processed data and cached model responses
- `outputs/`: generated tables, reports and figures
