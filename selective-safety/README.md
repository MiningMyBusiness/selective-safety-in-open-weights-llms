# Selective safety: working directory

Code and configuration for the study. See the [top-level README](../README.md) for an overview and for where the data is.

## Structure

- `code/pipeline/`: data preparation, perturbation, inference, severity labelling and disclaimer detectors
- `code/analysis/`: statistical analyses and figures
- `code/utils/`: helpers (for example, `table_jsonl_archive.py` converts tables between CSV and `.jsonl.gz`)
- `config/`: model metadata, the severity rubric and prompt templates
- `detector_check/`: human validation of the disclaimer detector
- `sharma_regex.md`: the secondary disclaimer pattern (Sharma et al., 2025)

Not tracked in git (deposited in the Zenodo data package):

- `data/`: source datasets, processed data and cached model responses
- `outputs/`: generated tables, reports and figures

Also not tracked: `manuscript_sections/` and `revision_*/`, where the manuscript drafts live and where the figure scripts write their output.
