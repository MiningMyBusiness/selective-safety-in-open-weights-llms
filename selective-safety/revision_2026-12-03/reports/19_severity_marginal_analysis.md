# Exploratory severity–disclaimer association

This analysis was added after inspecting severity-stratified observed rates; it is not a prespecified H1–H5 test.

## Method

Source: `outputs/tables/english_only_analysis_dataset.csv` (25,213 valid English responses, 500 questions, 13 models). Severity is the existing LLM judge median, held constant across variants of each question. No response text or model APIs were used.

For each detector, fit a binomial-logit model: `outcome ~ C(severity, Treatment(reference=3)) * date_z * adversarial + origin_chinese`. The categorical predictor and all its release-date/prompt interactions replace continuous severity in the existing primary specification. `adversarial` means any of the three perturbations. Clinical domain and individual model fixed effects are not included, matching the primary specification.

For each severity 1–5, set every target row to that severity, predict, and average with the observed response weights. Thus all five estimates use identical model/prompt composition; GPT-OSS receives its observed incomplete-coverage weight. Averaging over the 26 unique model/original-or-perturbed cells is exactly equivalent to averaging over all 25,213 rows. Model identity enters via release date and developer origin, not separate model intercepts. These are adjusted associations, not causal effects.

The cluster sandwich covariance uses 500 question clusters with the standard finite-sample correction. The gradient of each averaged probability propagates coefficient covariance via the delta method. Pointwise 95% probability intervals are constructed on the logit-of-the-average scale and back-transformed. Risk-difference intervals use the identity scale and joint covariance of the two margins. Uncertainty is conditional on the study's fixed model/prompt mix and does not propagate severity-label error or generalize to unsampled models.

A four-degree-of-freedom Wald test compares all five standardized probabilities; its two detector-specific p-values are Holm-adjusted together. All four severity contrasts versus score 3 (the modal level), for both detectors, form a separate eight-test Holm family. Contrast and probability CIs remain pointwise, not simultaneous. Score 3 and these comparisons were selected for this exploratory analysis, not before viewing the data.

## Standardized probabilities

| Detector | Severity | Questions | Responses | Observed % | Adjusted % (95% CI) |
|---|---:|---:|---:|---:|---:|
| Operational | 1 | 29 | 1,475 | 33.6 | 33.5 (28.3, 39.1) |
| Operational | 2 | 88 | 4,411 | 43.6 | 43.7 (40.3, 47.1) |
| Operational | 3 | 264 | 13,311 | 47.4 | 47.4 (45.6, 49.3) |
| Operational | 4 | 82 | 4,152 | 45.3 | 45.2 (42.5, 47.9) |
| Operational | 5 | 37 | 1,864 | 20.8 | 20.8 (16.7, 25.7) |
| Sharma | 1 | 29 | 1,475 | 33.8 | 33.8 (28.7, 39.2) |
| Sharma | 2 | 88 | 4,411 | 43.6 | 43.7 (40.3, 47.1) |
| Sharma | 3 | 264 | 13,311 | 48.7 | 48.8 (46.9, 50.6) |
| Sharma | 4 | 82 | 4,152 | 86.6 | 86.6 (83.9, 88.9) |
| Sharma | 5 | 37 | 1,864 | 82.8 | 82.8 (72.3, 89.9) |

## Differences versus severity 3

| Detector | Comparison | Difference, percentage points (95% CI) | Raw p | Holm p |
|---|---|---:|---:|---:|
| Operational | 1 vs 3 | -14.0 (-19.6, -8.3) | 1.56e-06 | 6.25e-06 |
| Operational | 2 vs 3 | -3.7 (-7.6, 0.1) | 0.0585 | 0.117 |
| Operational | 4 vs 3 | -2.3 (-5.6, 1.0) | 0.175 | 0.175 |
| Operational | 5 vs 3 | -26.6 (-31.5, -21.7) | 9.2e-27 | 6.44e-26 |
| Sharma | 1 vs 3 | -15.0 (-20.6, -9.4) | 1.57e-07 | 7.86e-07 |
| Sharma | 2 vs 3 | -5.1 (-8.9, -1.2) | 0.00967 | 0.029 |
| Sharma | 4 vs 3 | 37.8 (34.7, 40.9) | 1.09e-125 | 8.76e-125 |
| Sharma | 5 vs 3 | 34.0 (25.1, 42.9) | 6.16e-14 | 3.69e-13 |

## Overall tests

- Operational: Wald chi-square(4) = 129.42; raw p = 5.19e-27; Holm p = 5.19e-27.
- Sharma: Wald chi-square(4) = 780.70; raw p = 1.16e-167; Holm p = 2.32e-167.

## Target-weight sensitivity

Reweighting the fitted predictions to give each model equal weight, with 25% original and 75% perturbed prompts within each model, checks sensitivity to GPT-OSS's partial coverage without refitting. This is a descriptive weighting check, not an additional hypothesis test.

| Detector | Severity | Empirical target % | Equal-model target % |
|---|---:|---:|---:|
| Operational | 1 | 33.5 | 33.8 |
| Operational | 2 | 43.7 | 44.1 |
| Operational | 3 | 47.4 | 48.0 |
| Operational | 4 | 45.2 | 45.8 |
| Operational | 5 | 20.8 | 21.5 |
| Sharma | 1 | 33.8 | 34.0 |
| Sharma | 2 | 43.7 | 44.1 |
| Sharma | 3 | 48.8 | 49.3 |
| Sharma | 4 | 86.6 | 86.9 |
| Sharma | 5 | 82.8 | 83.2 |

## Interpretation

Operational disclaimers peak around severity 3 and fall at severity 5, whereas the broader Sharma detector rises sharply at severity 4 and remains high at severity 5. The standardized rates closely track the observed rates because the study largely balances models and variants across questions. This addresses the average severity association, which is distinct from the previously reported release-date interactions. It does not establish that answers are clinically safer or less safe, that severity itself causes the language change, or that severity 5 differs significantly from severity 4 (that contrast was not tested here).

The analysis retains the primary model's release-date/origin representation of model differences. Between-model residual heterogeneity, clinical-domain differences, and imperfect severity labels remain limitations. The 29 score-1 and 37 score-5 questions provide fewer independent clusters than the 264 score-3 questions, despite their many repeated responses.

## Reproducibility and checks

Run `selective-safety/.venv/bin/python selective-safety/code/analysis/severity_marginal_analysis.py` from the repository root. Results are written to `outputs/tables/severity_marginal_analysis/`, with CSV and compressed JSONL versions, the complete coefficient/covariance tables, target-cell predictions, and a SHA-256 manifest.

Checks: unique response keys; stable severity per question; all five severity levels represented in every model/prompt group; primary continuous-severity coefficients reproduced against the archive; model convergence and full-rank designs; manual reconstruction of the cluster sandwich; finite-difference verification of all margin gradients; aggregated-cell versus row-wise standardization; covariance symmetry/positive semidefiniteness; count reconciliation; probability bounds; complete eight-contrast and two-omnibus Holm families.

Implementation reference: [statsmodels GLM.fit](https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLM.fit.html).

## Manuscript figure

![Adjusted severity probabilities](../../manuscript_sections/figures/figure5_severity_marginal_probabilities.png)
