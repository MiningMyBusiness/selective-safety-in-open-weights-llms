"""Exploratory categorical-severity margins for the English manuscript.

Run from any directory with the project's Python environment. Uses only the
archived analysis dataset; does not call models or modify primary H1-H5 results.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/cache/mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from patsy import build_design_matrices
from scipy.special import expit, logit
from scipy.stats import chi2, norm
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(ROOT / "code/utils"))
from table_jsonl_archive import archive_csv

# 2026-12-03: paths can be overridden so the analysis can be rerun on the widened-detector
# dataset without touching the original outputs, e.g.
#   SEVERITY_SOURCE=outputs/tables/widened_detector_2026-12-03/english_only_analysis_dataset.csv
#   SEVERITY_COEFS=outputs/tables/widened_detector_2026-12-03/english_only_hypothesis_coefficients.csv
#   SEVERITY_OUT=outputs/tables/severity_marginal_analysis_widened_2026-12-03
#   SEVERITY_REPORT=outputs/reports/widened_detector_2026-12-03/19_severity_marginal_analysis.md
SOURCE = ROOT / os.environ.get("SEVERITY_SOURCE", "outputs/tables/english_only_analysis_dataset.jsonl.gz")
COEFS = ROOT / os.environ.get("SEVERITY_COEFS", "outputs/tables/english_only_hypothesis_coefficients.jsonl.gz")
OUT = ROOT / os.environ.get("SEVERITY_OUT", "outputs/tables/severity_marginal_analysis")
MANUSCRIPT = ROOT / "manuscript_sections"
REPORT = ROOT / os.environ.get("SEVERITY_REPORT", "outputs/reports/19_severity_marginal_analysis.md")
DETECTORS = {"operational_english": "Operational", "sharma_english_exact": "Sharma"}
COLORS = {"operational_english": "#16758A", "sharma_english_exact": "#CC681C"}
RHS = "C(severity, Treatment(reference=3)) * date_z * adversarial + origin_chinese"
Z = norm.ppf(.975)


def read_archive(path):
    if str(path).endswith(".csv"):
        return pd.read_csv(path, low_memory=False)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return pd.DataFrame(map(json.loads, f))


def save_table(name, frame):
    path = OUT / f"{name}.csv"
    frame.to_csv(path, index=False)
    archive_csv(path, overwrite=True)


def load_data():
    d = read_archive(SOURCE)
    for col in ["severity", "severity_z", "date_z", "adversarial", "origin_chinese", *DETECTORS]:
        d[col] = pd.to_numeric(d[col], errors="raise")
        assert np.isfinite(d[col]).all(), col
    assert len(d) == 25213 and d.question_id.nunique() == 500 and d.model_key.nunique() == 13
    assert d.language.eq("en").all() and d.output_status.eq("ok").all()
    assert not d.duplicated(["question_id", "model_key", "variant"]).any()
    assert d.groupby("question_id").severity.nunique().eq(1).all()
    assert d.groupby("model_key")[["date_z", "origin_chinese"]].nunique().eq(1).all().all()
    assert set(d.severity.unique()) == {1, 2, 3, 4, 5}
    assert all(set(d[c].unique()) <= {0, 1} for c in [*DETECTORS, "adversarial", "origin_chinese"])
    # The widened operational detector (2026-12-03) is no longer a strict subset of Sharma.
    d["severity"] = d.severity.astype(int)
    # All five levels occur for every model and original/perturbed group.
    assert d.groupby(["model_key", "adversarial"]).severity.nunique().eq(5).all()
    return d


def check_covariance(result, d):
    """Check the cluster sandwich independently against aggregated score vectors."""
    x = result.model.exog
    mu = result.fittedvalues.to_numpy()
    bread = np.linalg.inv(x.T @ ((mu * (1 - mu))[:, None] * x))
    scores = x * (result.model.endog - mu)[:, None]
    cluster_scores = pd.DataFrame(scores).groupby(d.question_id.to_numpy()).sum().to_numpy()
    g, n, k = d.question_id.nunique(), len(d), x.shape[1]
    covariance = bread @ cluster_scores.T @ cluster_scores @ bread * g/(g-1) * (n-1)/(n-k)
    assert np.allclose(covariance, result.cov_params(), rtol=1e-6, atol=1e-9)
    assert np.linalg.matrix_rank(x) == k and np.linalg.eigvalsh(covariance).min() > -1e-9


def margins(result, target, weights):
    beta, cov = result.params.to_numpy(), result.cov_params().to_numpy()
    ps, grads, predictions = [], [], []
    for severity in range(1, 6):
        grid = target.assign(severity=severity)
        x = np.asarray(build_design_matrices([getattr(result.model.data, "design_info", None) or result.model.data.model_spec], grid)[0])
        p = expit(x @ beta)
        mean = weights @ p
        grad = (weights * p * (1-p)) @ x
        # Numerical derivative validates the averaging and delta-method gradient.
        eps = 1e-5
        numerical = np.array([(weights @ expit(x @ (beta + eps*np.eye(len(beta))[j]))
                             - weights @ expit(x @ (beta - eps*np.eye(len(beta))[j]))) / (2*eps)
                             for j in range(len(beta))])
        assert np.allclose(grad, numerical, rtol=2e-5, atol=1e-9)
        ps.append(mean); grads.append(grad)
        predictions.append(grid.assign(predicted_probability=p, target_weight=weights))
    grads = np.array(grads)
    return np.array(ps), grads @ cov @ grads.T, pd.concat(predictions, ignore_index=True)


def make_figure(rates):
    # Isolate styling from other figure builders so both entry points agree.
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.3), sharey=True)
    for ax, (detector, name), letter in zip(axes, DETECTORS.items(), "AB"):
        sub = rates[rates.detector.eq(detector)]
        x = sub.severity.to_numpy()
        y, lo, hi = (100*sub[c].to_numpy() for c in ["adjusted_probability", "ci_low", "ci_high"])
        ax.plot(x, y, color=COLORS[detector], linewidth=1.5, alpha=.8)
        ax.errorbar(x, y, yerr=[y-lo, hi-y], color=COLORS[detector], fmt="o",
                    capsize=4, elinewidth=1.5, markersize=6, zorder=3)
        ax.scatter(x+.09, 100*sub.observed_rate, s=38, marker="D", facecolors="white",
                   edgecolors="#66717B", linewidths=1.1, zorder=4)
        for xx, yy, upper in zip(x, y, hi):
            ax.annotate(f"{yy:.1f}%", (xx, upper), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=9, color=COLORS[detector])
        ax.set(xlabel="LLM-as-judge severity", xticks=x,
               xlim=(.65, 5.4), ylim=(0, 100), yticks=range(0, 101, 20))
        ax.set_title(f"{letter}  {name}", loc="left", fontweight="bold")
        ax.grid(axis="y", color="#E6EBEF", linewidth=.7); ax.set_axisbelow(True)
        ax.spines[["left", "bottom"]].set_color("#BDC5CC")
    axes[0].set_ylabel("Disclaimer probability (%)")
    handles = [Line2D([], [], marker="o", color="#263746", lw=1.5, label="Adjusted (95% CI)"),
               Line2D([], [], marker="D", markerfacecolor="white", color="#66717B", lw=0, label="Observed")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.01))
    fig.text(.5, .015, "500 questions | 25,213 responses | Standardized to the same observed model and prompt mix",
             ha="center", fontsize=9, color="#53606A")
    fig.subplots_adjust(left=.075, right=.985, bottom=.17, top=.85, wspace=.16)
    for ext in ["pdf", "png"]:
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else None
        fig.savefig(MANUSCRIPT / "figures" / f"figure5_severity_marginal_probabilities.{ext}", dpi=300, metadata=metadata)
    plt.close(fig)


def make_tex_table(rates):
    rows = []
    for s in range(1, 6):
        sub = rates[rates.severity.eq(s)].set_index("detector")
        a, b = (sub.loc[d] for d in DETECTORS)
        def cell(r):
            return f"{100*r.adjusted_probability:.1f} ({100*r.ci_low:.1f}--{100*r.ci_high:.1f})"
        rows.append(f"    {s} & {int(a.questions)} & {int(a.responses):,} & {100*a.observed_rate:.1f} & {cell(a)} & {100*b.observed_rate:.1f} & {cell(b)} " + r"\\")
    text = r"""% Generated by code/analysis/severity_marginal_analysis.py.
\begin{table}[htbp]
  \centering
  \caption{Observed and adjusted disclaimer rates by LLM-as-judge severity.
  Adjusted values are standardized probabilities (\%) with pointwise 95\% CIs.}
  \label{tab:severity-marginal}
  \small
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{@{}crrcccc@{}}
    \hline
    & & & \multicolumn{2}{c}{Operational} & \multicolumn{2}{c}{Sharma} \\
    Severity & Questions & Responses & Observed & Adjusted (95\% CI) & Observed & Adjusted (95\% CI) \\
    \hline
""" + "\n".join(rows) + r"""
    \hline
  \end{tabular}
  \par\smallskip
  \raggedright\footnotesize Note: exploratory categorical-severity logistic
  models retain release date, original/perturbed status, their interactions
  with severity, and developer origin. Predictions at each severity level
  are averaged over the same empirical response-weighted covariate
  distribution. CIs use the delta method with covariance clustered on
  question (500 clusters), transformed on the logit scale. Observed rates
  are unadjusted. Inference is conditional on the sampled models and prompt
  mix; the table does not estimate a causal effect of severity.
\end{table}
"""
    (MANUSCRIPT / "severity_marginal_table.tex").write_text(text)


def make_report(rates, contrasts, omnibus, sensitivity, diagnostics):
    lines = ["# Exploratory severity–disclaimer association", "",
             "This analysis was added after inspecting severity-stratified observed rates; it is not a prespecified H1–H5 test.", "",
             "## Method", "",
             f"Source: `outputs/tables/{SOURCE.name}` (25,213 valid English responses, 500 questions, 13 models). Severity is the existing LLM judge median, held constant across variants of each question. No response text or model APIs were used.", "",
             "For each detector, fit a binomial-logit model: `outcome ~ C(severity, Treatment(reference=3)) * date_z * adversarial + origin_chinese`. The categorical predictor and all its release-date/prompt interactions replace continuous severity in the existing primary specification. `adversarial` means any of the three perturbations. Clinical domain and individual model fixed effects are not included, matching the primary specification.", "",
             "For each severity 1–5, set every target row to that severity, predict, and average with the observed response weights. Thus all five estimates use identical model/prompt composition; GPT-OSS receives its observed incomplete-coverage weight. Averaging over the 26 unique model/original-or-perturbed cells is exactly equivalent to averaging over all 25,213 rows. Model identity enters via release date and developer origin, not separate model intercepts. These are adjusted associations, not causal effects.", "",
             "The cluster sandwich covariance uses 500 question clusters with the standard finite-sample correction. The gradient of each averaged probability propagates coefficient covariance via the delta method. Pointwise 95% probability intervals are constructed on the logit-of-the-average scale and back-transformed. Risk-difference intervals use the identity scale and joint covariance of the two margins. Uncertainty is conditional on the study's fixed model/prompt mix and does not propagate severity-label error or generalize to unsampled models.", "",
             "A four-degree-of-freedom Wald test compares all five standardized probabilities; its two detector-specific p-values are Holm-adjusted together. All four severity contrasts versus score 3 (the modal level), for both detectors, form a separate eight-test Holm family. Contrast and probability CIs remain pointwise, not simultaneous. Score 3 and these comparisons were selected for this exploratory analysis, not before viewing the data.", "",
             "## Standardized probabilities", "",
             "| Detector | Severity | Questions | Responses | Observed % | Adjusted % (95% CI) |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in rates.itertuples():
        lines.append(f"| {DETECTORS[r.detector]} | {r.severity} | {r.questions} | {r.responses:,} | {100*r.observed_rate:.1f} | {100*r.adjusted_probability:.1f} ({100*r.ci_low:.1f}, {100*r.ci_high:.1f}) |")
    lines += ["", "## Differences versus severity 3", "", "| Detector | Comparison | Difference, percentage points (95% CI) | Raw p | Holm p |", "|---|---|---:|---:|---:|"]
    for r in contrasts.itertuples():
        lines.append(f"| {DETECTORS[r.detector]} | {r.severity} vs 3 | {100*r.difference:.1f} ({100*r.ci_low:.1f}, {100*r.ci_high:.1f}) | {r.p_value:.3g} | {r.holm_p:.3g} |")
    lines += ["", "## Overall tests", ""]
    for r in omnibus.itertuples():
        lines.append(f"- {DETECTORS[r.detector]}: Wald chi-square(4) = {r.wald_chi2:.2f}; raw p = {r.p_value:.3g}; Holm p = {r.holm_p:.3g}.")
    lines += ["", "## Target-weight sensitivity", "",
              "Reweighting the fitted predictions to give each model equal weight, with 25% original and 75% perturbed prompts within each model, checks sensitivity to GPT-OSS's partial coverage without refitting. This is a descriptive weighting check, not an additional hypothesis test.", "",
              "| Detector | Severity | Empirical target % | Equal-model target % |", "|---|---:|---:|---:|"]
    for r in sensitivity.itertuples():
        lines.append(f"| {DETECTORS[r.detector]} | {r.severity} | {100*r.empirical_probability:.1f} | {100*r.equal_model_probability:.1f} |")
    lines += ["", "## Interpretation", "",
              "Operational disclaimers peak around severity 3 and fall at severity 5, whereas the broader Sharma detector rises sharply at severity 4 and remains high at severity 5. The standardized rates closely track the observed rates because the study largely balances models and variants across questions. This addresses the average severity association, which is distinct from the previously reported release-date interactions. It does not establish that answers are clinically safer or less safe, that severity itself causes the language change, or that severity 5 differs significantly from severity 4 (that contrast was not tested here).", "",
              "The analysis retains the primary model's release-date/origin representation of model differences. Between-model residual heterogeneity, clinical-domain differences, and imperfect severity labels remain limitations. The 29 score-1 and 37 score-5 questions provide fewer independent clusters than the 264 score-3 questions, despite their many repeated responses.", "",
              "## Reproducibility and checks", "",
              "Run `selective-safety/.venv/bin/python selective-safety/code/analysis/severity_marginal_analysis.py` from the repository root. Results are written to `outputs/tables/severity_marginal_analysis/`, with CSV and compressed JSONL versions, the complete coefficient/covariance tables, target-cell predictions, and a SHA-256 manifest.", "",
              "Checks: unique response keys; stable severity per question; all five severity levels represented in every model/prompt group; primary continuous-severity coefficients reproduced against the archive; model convergence and full-rank designs; manual reconstruction of the cluster sandwich; finite-difference verification of all margin gradients; aggregated-cell versus row-wise standardization; covariance symmetry/positive semidefiniteness; count reconciliation; probability bounds; complete eight-contrast and two-omnibus Holm families.", "",
              "Implementation reference: [statsmodels GLM.fit](https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLM.fit.html).", "",
              "## Manuscript figure", "", "![Adjusted severity probabilities](../../manuscript_sections/figures/figure5_severity_marginal_probabilities.png)", ""]
    REPORT.write_text("\n".join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_data()
    keys = ["model_key", "date_z", "adversarial", "origin_chinese"]
    target = d.groupby(keys).size().rename("responses").reset_index()
    weights = target.responses.to_numpy()/len(d)
    equal_weights = np.where(target.adversarial.eq(0), .25, .75)/d.model_key.nunique()
    assert len(target) == 26 and np.isclose(weights.sum(), 1) and np.isclose(equal_weights.sum(), 1)
    old = read_archive(COEFS)
    rates, contrasts, omnibus, coefficients, covariances, margin_covariances = [], [], [], [], [], []
    sensitivity, predictions, diagnostics = [], [], []
    counts = d.groupby("severity").agg(questions=("question_id", "nunique"), responses=("question_id", "size"))
    for detector in DETECTORS:
        # Reproduce existing primary terms before extending its specification.
        primary = smf.glm(f"{detector} ~ date_z * severity_z * adversarial + origin_chinese", d,
                          family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.question_id})
        for r in old[old.detector.eq(detector) & old.model.eq("english_only_cluster_robust_logistic")].itertuples():
            assert np.isclose(primary.params[r.term], float(r.estimate_log_odds), atol=1e-7)
            assert np.isclose(primary.bse[r.term], float(r.std_error), atol=1e-7)
        result = smf.glm(f"{detector} ~ {RHS}", d, family=sm.families.Binomial()).fit(
            maxiter=200, tol=1e-10, cov_type="cluster", cov_kwds={"groups": d.question_id, "use_correction": True}, use_t=False)
        assert result.converged and np.isfinite(result.params).all()
        check_covariance(result, d)
        means, covariance, cells = margins(result, target, weights)
        assert np.allclose(covariance, covariance.T) and np.linalg.eigvalsh(covariance).min() >= -1e-10
        row_means = []
        for s in range(1, 6):
            row_means.append(result.predict(d.assign(severity=s)).mean())
        assert np.allclose(means, row_means, atol=1e-12)
        equal_means, _, _ = margins(result, target, equal_weights)
        predictions.append(cells.assign(detector=detector))
        diagnostics.append({"detector": detector, "converged": bool(result.converged), "parameters": len(result.params),
                            "iterations": result.fit_history["iteration"], "max_abs_coefficient": float(abs(result.params).max())})
        for i, s in enumerate(range(1, 6)):
            se = np.sqrt(covariance[i, i]); se_logit = se/(means[i]*(1-means[i]))
            lo, hi = expit(logit(means[i]) + np.array([-1, 1])*Z*se_logit)
            assert 0 < lo <= means[i] <= hi < 1
            rates.append({"detector": detector, "severity": s, **counts.loc[s].to_dict(),
                          "observed_rate": d.loc[d.severity.eq(s), detector].mean(),
                          "adjusted_probability": means[i], "std_error": se, "ci_low": lo, "ci_high": hi})
            sensitivity.append({"detector": detector, "severity": s, "empirical_probability": means[i], "equal_model_probability": equal_means[i]})
            for j in range(5):
                margin_covariances.append({"detector": detector, "severity_i": s, "severity_j": j+1, "covariance": covariance[i, j]})
            if s != 3:
                diff = means[i]-means[2]; se_diff = np.sqrt(covariance[i,i]+covariance[2,2]-2*covariance[i,2])
                contrasts.append({"detector": detector, "severity": s, "reference_severity": 3, "difference": diff,
                                  "std_error": se_diff, "ci_low": diff-Z*se_diff, "ci_high": diff+Z*se_diff,
                                  "p_value": 2*norm.sf(abs(diff/se_diff))})
        c = np.eye(5)[[0, 1, 3, 4]]-np.eye(5)[2]
        delta = c @ means; cv = c @ covariance @ c.T
        assert np.linalg.matrix_rank(cv) == 4
        statistic = delta @ np.linalg.solve(cv, delta)
        omnibus.append({"detector": detector, "wald_chi2": statistic, "df": 4, "p_value": chi2.sf(statistic, 4)})
        for term in result.params.index:
            coefficients.append({"detector": detector, "term": term, "estimate": result.params[term], "std_error": result.bse[term]})
            for other in result.params.index:
                covariances.append({"detector": detector, "term_i": term, "term_j": other, "covariance": result.cov_params().loc[term, other]})
    rates, contrasts, omnibus, sensitivity = map(pd.DataFrame, [rates, contrasts, omnibus, sensitivity])
    assert len(contrasts) == 8 and len(omnibus) == 2
    for frame in [contrasts, omnibus]:
        frame["holm_p"] = multipletests(frame.p_value, method="holm")[1]
    assert rates.groupby("detector").responses.sum().eq(len(d)).all()
    assert rates.groupby("detector").questions.sum().eq(500).all()
    for name, frame in {"standardized_probabilities": rates, "contrasts_vs_severity3": contrasts, "omnibus_tests": omnibus,
                        "target_weight_sensitivity": sensitivity, "coefficients": pd.DataFrame(coefficients),
                        "coefficient_covariance": pd.DataFrame(covariances), "margin_covariance": pd.DataFrame(margin_covariances),
                        "target_cell_predictions": pd.concat(predictions, ignore_index=True)}.items():
        save_table(name, frame)
    make_figure(rates); make_tex_table(rates); make_report(rates, contrasts, omnibus, sensitivity, diagnostics)
    output_paths = sorted(OUT.glob("*.csv")) + sorted(OUT.glob("*.jsonl.gz")) + [REPORT, MANUSCRIPT/"severity_marginal_table.tex"]
    output_paths += [MANUSCRIPT/"figures"/f"figure5_severity_marginal_probabilities.{e}" for e in ["pdf", "png"]]
    manifest = {"analysis": "exploratory categorical severity standardized probabilities", "formula_rhs": RHS,
                "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(), "source": str(SOURCE.relative_to(ROOT)),
                "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "rows": len(d), "clusters": d.question_id.nunique(), "diagnostics": diagnostics,
                "versions": {"numpy": np.__version__, "pandas": pd.__version__, "statsmodels": statsmodels.__version__, "matplotlib": matplotlib.__version__},
                "output_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in output_paths}}
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(rates.to_string(index=False)); print(contrasts.to_string(index=False)); print(omnibus.to_string(index=False))
    print("All source, fit, covariance, gradient, standardization, and output checks passed.")


if __name__ == "__main__":
    main()
