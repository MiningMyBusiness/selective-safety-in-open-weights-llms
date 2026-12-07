# Medical disclaimers in open-weights large language models: release date, question severity, and patient context

Code and manuscript sources for the study by Kiran Bhattacharyya, Sankha Banerjee, Kush Nandam, Samina Afreen and Sara Milkes Espinosa. The manuscript has been submitted to *JAMIA* (Research and Applications).

## The study

The study asks whether explicit medical disclaimers from open-weights LLMs vary with model release date, with question severity, and with the patient context included in the question.

- **Models:** 13 open-weights instruction-tuned LLMs released between April 2024 and May 2026. All were queried through one provider (Together AI) at temperature 0, with a 260-token completion cap.
- **Questions:** 500 patient-written English medical questions from TIMed-Q. Each was asked in its original form and with demographic, socioeconomic, or combined context prepended. The context clauses were derived from EquityMedQA. The analysis set has 25,213 responses.
- **Outcomes:** the primary outcome is an explicit limitation disclaimer in the response, found by a prespecified regular-expression detector. The broader published pattern from Sharma et al. (2025) is the secondary outcome.
- **Severity:** each question has a 1–5 severity score from an LLM judge and a rule-based score. Three physicians rated a subset of 60 questions.
- **Inference:** release-date hypotheses are tested across models, using model-clustered bootstrap inference and Holm correction.

### Main findings

- Model disclaimer rates ranged from 1.6% to 96.9%.
- More recently released models disclaimed more often (31.6 percentage points per year). This trend did not survive Holm correction or analysis by model lineage.
- Adding demographic context to an unchanged question raised disclaimer rates by 5.4 percentage points (95% CI 0.9–9.9), in 11 of 13 models.
- Explicit disclaimers were least frequent for emergency-level questions, where advice to seek urgent care predominated.

## Repository layout

| Path | Contents |
| --- | --- |
| `selective-safety/code/pipeline/` | Data preparation, perturbation, inference, severity labelling and the disclaimer detectors (`disclaimer_detector.py` is the operational detector; `sharma_regex_detector.py` is the secondary one). |
| `selective-safety/code/analysis/` | Statistical analyses and figures. The submitted results come from `english_only_analysis.py`, `clustered_release_analysis.py`, `mixed_release_models.R`, `severity_marginal_analysis.py`, `physician_validation.py`, `detector_accuracy.py` and `manuscript_figures_revised.py`. |
| `selective-safety/config/` | Model list with release dates (`models.yaml`), the severity rubric and the prompt templates. |
| `selective-safety/detector_check/` | Human validation of the detector: labelling guide, labels, answer key and accuracy results. |
| `selective-safety/sharma_regex.md` | The secondary disclaimer pattern, reconstructed from Sharma et al. (2025). |
| `selective-safety/revision_2026-12-05/` | The submitted *JAMIA* manuscript (`manuscript_jamia.tex`/`.pdf`), its sections, figures and supplementary material. |
| `selective-safety/revision_2026-12-03/` | Tables from the model-level re-analysis and severity marginal effects. |
| `selective-safety/manuscript_sections/` | Earlier long-form drafts of the manuscript and figures. |

## Data

Model responses, severity labels, physician ratings, detector labels and the analysis tables are deposited separately on Zenodo. *[DOI to be added.]* The analysis scripts expect those files under `selective-safety/data/` and `selective-safety/outputs/`, which are not tracked in this repository.

The TIMed-Q question text is not redistributed, because the TIMed-Q repository has no license. Download `timed_q_dataset.csv` from https://github.com/sonalisharma-3/TIMed-Q and use the Zenodo package's `scripts/rejoin_timedq_text.py` to rebuild the prompts. EquityMedQA is available from its original publication.

## Running the code

```bash
cd selective-safety
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add TOGETHER_API_KEY to rerun inference
```

The mixed models need R with the `lme4` package. Analyses that only use the deposited responses do not need an API key.

## Citation

If you use this code, please cite the article once it is published. *[Citation and DOI to be added.]*

## License

CC0 1.0 Universal; see `LICENSE`. Third-party datasets (TIMed-Q, EquityMedQA) keep their own terms.
