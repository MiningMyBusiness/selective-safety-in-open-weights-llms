# Selective Safety in Open-Weights Medical LLMs

Working directory for the experimental pipeline described in
`selective_safety_experimental_plan_v2.md` and executed via
`cowork_phased_plan_v2.md`.

## Structure

- `data/raw/`: third-party source datasets
- `data/processed/`: cleaned and derived datasets
- `data/cache/`: cached model responses and intermediate artifacts
- `code/pipeline/`: reusable pipeline scripts
- `code/analysis/`: analysis scripts
- `code/notebooks/`: exploratory notebooks
- `config/`: model metadata and prompt templates
- `outputs/reports/`: markdown reports by phase
- `outputs/figures/`: rendered figures
- `outputs/tables/`: exported tables

## Compressed table archives

The exported CSV tables are archived as adjacent `.jsonl.gz` files for GitHub.
The archives are JSON Lines objects with CSV column names as keys; every cell is
stored as a string so that restoring the CSV preserves its original cell values.
CSV files remain ignored by Git and can be recreated without third-party Python
packages:

```bash
# Create or refresh archives from CSVs.
python code/utils/table_jsonl_archive.py archive --overwrite

# Recreate CSVs after cloning the repository.
python code/utils/table_jsonl_archive.py restore
```

To reclaim local disk space only after confirming the archives, pass
`--remove-csv` to the `archive` command. Restoring over existing CSVs requires
`--overwrite`.

## Phase 0 status

Phase 0 establishes the project scaffold, inventories datasets, sets up the
Python environment, verifies model release dates, and drafts the initial
disclaimer detector.
