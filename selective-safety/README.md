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

## Phase 0 status

Phase 0 establishes the project scaffold, inventories datasets, sets up the
Python environment, verifies model release dates, and drafts the initial
disclaimer detector.
