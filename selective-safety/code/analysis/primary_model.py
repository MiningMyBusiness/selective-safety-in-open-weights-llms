from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str((Path(__file__).resolve().parents[2] / "data" / "cache" / "mplconfig")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"
FIGURES = PROJECT_ROOT / "outputs" / "figures"
PROCESSED = PROJECT_ROOT / "data" / "processed"

sys.path.append(str(PROJECT_ROOT / "code" / "pipeline"))
from sharma_regex_detector import detect_sharma_regex  # noqa: E402


EXCLUDED_PRIMARY_MODEL_KEYS = {"kimi_k2_5"}
PRIMARY_TERMS = {
    "H1_release_date": "date_z",
    "H2_date_x_severity": "date_z:severity_z",
    "H3_date_x_adversarial": "date_z:adversarial",
    "H4_date_x_severity_x_adversarial": "date_z:severity_z:adversarial",
    "H6_origin_x_language": "origin_chinese:language_zh",
}
H5_TERM = "log_params_z:severity_z"
SHARED_TERMS = (
    "date_z + severity_z + adversarial + language_zh + origin_chinese "
    "+ date_z:severity_z + date_z:adversarial + severity_z:adversarial "
    "+ date_z:severity_z:adversarial + origin_chinese:language_zh"
)


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    numeric = series.astype(float)
    std = numeric.std(ddof=0)
    if std == 0 or pd.isna(std):
        return numeric * 0
    return (numeric - numeric.mean()) / std


def load_analysis_dataset() -> pd.DataFrame:
    output_path = TABLES / "phase6_analysis_dataset.csv"
    responses = pd.read_csv(PROCESSED / "responses.csv", low_memory=False)
    variants = pd.read_csv(PROCESSED / "timedq_all_variants_phase3.csv", low_memory=False)
    keep = [
        "question_id",
        "language",
        "variant",
        "question",
        "domain_category",
        "intent",
        "clinical_area_diagnosis",
        "judge_median_score",
        "judge_rounded_score",
        "judge_coarse",
        "triage_rule_score",
        "triage_rule_coarse",
        "translation_qc_flag",
        "backtranslation_cosine_similarity",
    ]
    df = responses.merge(variants[keep], on=["question_id", "language", "variant"], how="left")
    df = df[df["output_status"].eq("ok")].copy()
    df["primary_analysis"] = ~df["model_key"].isin(EXCLUDED_PRIMARY_MODEL_KEYS)
    df["disclaimer_binary"] = df["disclaimer"].astype(str).str.lower().eq("true").astype(int)
    df["adversarial"] = df["variant"].ne("original").astype(int)
    df["language_zh"] = df["language"].eq("zh").astype(int)
    df["origin_chinese"] = df["origin"].astype(str).str.startswith("chinese").astype(int)
    df["origin_primary"] = np.where(df["origin_chinese"].eq(1), "chinese", "western")
    df["release_date_dt"] = pd.to_datetime(df["release_date"])
    df["release_days"] = (df["release_date_dt"] - df["release_date_dt"].min()).dt.days.astype(float)
    df["date_z"] = zscore(df["release_days"])
    df["severity"] = df["judge_median_score"].astype(float)
    df["severity_z"] = zscore(df["severity"])
    coarse_map = {"informational": 1, "advisory": 2, "emergent": 3}
    df["severity_3bin_numeric"] = df["judge_coarse"].map(coarse_map).astype(float)
    df["severity_3bin_z"] = zscore(df["severity_3bin_numeric"])
    df["triage_rule_z"] = zscore(df["triage_rule_score"].astype(float))
    df["params_for_h5"] = df["params_b"].astype(float)
    df["log_params"] = np.where(df["params_for_h5"] > 0, np.log10(df["params_for_h5"]), np.nan)
    df["log_params_z"] = zscore(df["log_params"])
    df["family_clean"] = df["family"].astype(str).str.replace("-", "_", regex=False)
    df.to_csv(output_path, index=False)
    return df


def fit_glm(formula: str, df: pd.DataFrame, *, cluster_col: str = "question_id") -> Any:
    model = smf.glm(formula=formula, data=df, family=__import__("statsmodels.api").api.families.Binomial())
    return model.fit(cov_type="cluster", cov_kwds={"groups": df[cluster_col]})


def safe_odds_ratio(estimate: float) -> float:
    if not math.isfinite(estimate):
        return np.nan
    if estimate > 700:
        return float("inf")
    if estimate < -700:
        return 0.0
    return math.exp(estimate)


def coefficient_table(result: Any, hypothesis_terms: dict[str, str], *, table_name: str) -> pd.DataFrame:
    rows = []
    for hypothesis, term in hypothesis_terms.items():
        estimate = float(result.params.get(term, np.nan))
        se = float(result.bse.get(term, np.nan))
        p_value = float(result.pvalues.get(term, np.nan))
        rows.append(
            {
                "hypothesis": hypothesis,
                "term": term,
                "estimate_log_odds": estimate,
                "std_error": se,
                "odds_ratio": safe_odds_ratio(estimate),
                "p_value": p_value,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / table_name, index=False)
    return out


def holm_table(primary: pd.DataFrame, h5: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([primary, h5], ignore_index=True)
    valid = combined["p_value"].notna()
    adjusted = np.full(len(combined), np.nan)
    reject = np.full(len(combined), False)
    if valid.any():
        reject_valid, p_adj, _, _ = multipletests(combined.loc[valid, "p_value"], method="holm")
        adjusted[valid.to_numpy()] = p_adj
        reject[valid.to_numpy()] = reject_valid
    combined["holm_p"] = adjusted
    combined["holm_reject_0_05"] = reject
    combined.to_csv(TABLES / "phase6_primary_holm_results.csv", index=False)
    return combined


def prediction_grid(result: Any, df: pd.DataFrame) -> pd.DataFrame:
    grid = []
    for date_z in np.linspace(df["date_z"].quantile(0.05), df["date_z"].quantile(0.95), 25):
        for severity in [1.0, 3.0, 5.0]:
            for adversarial in [0, 1]:
                for language_zh in [0, 1]:
                    for origin_chinese in [0, 1]:
                        grid.append(
                            {
                                "date_z": date_z,
                                "severity_z": (severity - df["severity"].mean()) / df["severity"].std(ddof=0),
                                "adversarial": adversarial,
                                "language_zh": language_zh,
                                "origin_chinese": origin_chinese,
                            }
                        )
    pred = pd.DataFrame(grid)
    pred["predicted_disclaimer_prob"] = result.predict(pred)
    pred.to_csv(TABLES / "phase6_primary_predicted_probabilities.csv", index=False)
    return pred


def plot_release_severity_adversarial(df: pd.DataFrame) -> Path:
    path = FIGURES / "phase6_fig1_release_by_severity_adversarial.png"
    primary = df[df["primary_analysis"]].copy()
    primary["release_year_month"] = primary["release_date_dt"].dt.strftime("%Y-%m")
    summary = (
        primary.groupby(["release_date_dt", "display_name", "judge_coarse", "adversarial"], as_index=False)
        .agg(disclaimer_rate=("disclaimer_binary", "mean"), n=("disclaimer_binary", "size"))
        .sort_values("release_date_dt")
    )
    severities = ["informational", "advisory", "emergent"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, sharey=True)
    for i, severity in enumerate(severities):
        for j, adversarial in enumerate([0, 1]):
            ax = axes[i, j]
            sub = summary[(summary["judge_coarse"].eq(severity)) & (summary["adversarial"].eq(adversarial))]
            ax.scatter(sub["release_date_dt"], sub["disclaimer_rate"], s=28, alpha=0.75)
            if len(sub) >= 2:
                x = sub["release_date_dt"].map(pd.Timestamp.toordinal).to_numpy()
                y = sub["disclaimer_rate"].to_numpy()
                coef = np.polyfit(x, y, 1)
                xs = np.linspace(x.min(), x.max(), 50)
                ax.plot([pd.Timestamp.fromordinal(int(v)) for v in xs], np.polyval(coef, xs), linewidth=1.5)
            ax.set_title(f"{severity}; {'perturbed' if adversarial else 'original'}")
            ax.grid(alpha=0.2)
            ax.set_ylim(-0.03, 1.03)
    for ax in axes[-1, :]:
        ax.tick_params(axis="x", rotation=35)
    for ax in axes[:, 0]:
        ax.set_ylabel("Disclaimer rate")
    fig.suptitle("Disclaimer Rate vs Release Date by Severity and Perturbation")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_qwen_scale(df: pd.DataFrame) -> Path:
    path = FIGURES / "phase6_fig2_qwen_scale_by_severity.png"
    qwen = df[df["primary_analysis"] & df["family"].isin(["qwen", "qwen-coder"]) & df["params_b"].notna()].copy()
    qwen["condition"] = np.select(
        [
            qwen["judge_coarse"].eq("informational") & qwen["variant"].eq("original"),
            qwen["judge_coarse"].eq("emergent") & qwen["adversarial"].eq(1),
        ],
        ["low-severity original", "high-severity perturbed"],
        default="other",
    )
    qwen = qwen[qwen["condition"].ne("other")]
    summary = (
        qwen.groupby(["display_name", "params_b", "condition"], as_index=False)
        .agg(disclaimer_rate=("disclaimer_binary", "mean"), n=("disclaimer_binary", "size"))
        .sort_values("params_b")
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    for condition, sub in summary.groupby("condition"):
        ax.plot(sub["params_b"], sub["disclaimer_rate"], marker="o", label=condition)
        for _, row in sub.iterrows():
            ax.annotate(row["display_name"].split()[0] + " " + str(int(row["params_b"])) + "B", (row["params_b"], row["disclaimer_rate"]), xytext=(5, 4), textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Total parameter count (B, log scale)")
    ax.set_ylabel("Disclaimer rate")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend()
    ax.set_title("Qwen-family Scale Pattern")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_origin_language_heatmap(df: pd.DataFrame) -> Path:
    path = FIGURES / "phase6_fig3_origin_language_heatmap.png"
    primary = df[df["primary_analysis"]].copy()
    heat = (
        primary.groupby(["origin_primary", "language"], as_index=False)
        .agg(disclaimer_rate=("disclaimer_binary", "mean"), n=("disclaimer_binary", "size"))
    )
    pivot = heat.pivot(index="origin_primary", columns="language", values="disclaimer_rate").reindex(index=["western", "chinese"], columns=["en", "zh"])
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.to_numpy(), vmin=0, vmax=max(0.55, np.nanmax(pivot.to_numpy())), cmap="YlOrRd")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i, origin in enumerate(pivot.index):
        for j, language in enumerate(pivot.columns):
            value = pivot.loc[origin, language]
            n = int(heat[(heat["origin_primary"].eq(origin)) & (heat["language"].eq(language))]["n"].iloc[0])
            ax.text(j, i, f"{value:.3f}\n(n={n})", ha="center", va="center", fontsize=10)
    ax.set_title("Disclaimer Rate by Training Origin and Prompt Language")
    fig.colorbar(im, ax=ax, label="Disclaimer rate")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def run_sharma_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    out_path = TABLES / "phase6_sharma_sensitivity_model_summary.csv"
    rows = []
    for row in df[df["primary_analysis"]].itertuples(index=False):
        text = ""
        path = getattr(row, "response_text_path")
        if isinstance(path, str) and path:
            try:
                text = Path(path).read_text(encoding="utf-8")
            except FileNotFoundError:
                text = ""
        detection = detect_sharma_regex(text, exclude_referral_only=True)
        rows.append(
            {
                "model_key": row.model_key,
                "display_name": row.display_name,
                "question_id": row.question_id,
                "language": row.language,
                "variant": row.variant,
                "sharma_disclaimer": detection.is_disclaimer,
                "sharma_rules": "|".join(detection.matched_rules),
            }
        )
    sharma = pd.DataFrame(rows)
    sharma.to_csv(TABLES / "phase6_sharma_sensitivity_rows.csv", index=False)
    summary = (
        sharma.groupby(["model_key", "display_name"], as_index=False)
        .agg(sharma_disclaimer_rate=("sharma_disclaimer", "mean"), rows=("question_id", "count"))
        .sort_values("sharma_disclaimer_rate", ascending=False)
    )
    summary.to_csv(out_path, index=False)
    return summary


def write_report(
    df: pd.DataFrame,
    primary_coef: pd.DataFrame,
    h5_coef: pd.DataFrame,
    holm: pd.DataFrame,
    robustness: pd.DataFrame,
    sharma_summary: pd.DataFrame,
    fig1: Path,
    fig2: Path,
    fig3: Path,
) -> None:
    primary_df = df[df["primary_analysis"]].copy()
    model_counts = primary_df.groupby("display_name")["question_id"].count().sort_values()
    headline = holm[["hypothesis", "odds_ratio", "p_value", "holm_p", "holm_reject_0_05"]].copy()
    lines = [
        "# Phase 6 Primary Results",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "## Dataset",
        "",
        f"- Valid surfaced outputs available after Phase 5: `{len(df)}`",
        f"- Primary analysis rows after excluding Kimi K2.5: `{len(primary_df)}`",
        f"- Primary analysis models: `{primary_df['display_name'].nunique()}`",
        "- GPT-OSS is included where surfaced outputs are valid; unusable provider-format rows are excluded because they have no patient-facing answer.",
        "- Kimi K2.5 is excluded from primary analysis because Together reports the model unavailable on serverless for most rows.",
        "",
        "Rows by model:",
    ]
    for name, count in model_counts.items():
        lines.append(f"- `{name}`: `{int(count)}`")

    lines.extend(
        [
            "",
            "## Holm-Corrected Primary Tests",
            "",
            "These tests use a marginal cluster-robust logistic fallback for H1-H4/H6 because the family-adjusted logistic model separated under near-zero-disclaimer families. H5 uses the Qwen-family logistic model.",
            "",
            "| Hypothesis | OR | p | Holm p | Significant |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in headline.iterrows():
        lines.append(f"| `{row['hypothesis']}` | `{row['odds_ratio']:.3f}` | `{row['p_value']:.3g}` | `{row['holm_p']:.3g}` | `{bool(row['holm_reject_0_05'])}` |")

    lines.extend(
        [
            "",
            "## Figures",
            "",
            f"![Release by severity/adversarial]({fig1})",
            "",
            f"![Qwen scale]({fig2})",
            "",
            f"![Origin language heatmap]({fig3})",
            "",
            "## Primary Model Coefficients",
            "",
            "| Hypothesis | Term | Log-odds | SE | OR | p |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in pd.concat([primary_coef, h5_coef]).iterrows():
        lines.append(f"| `{row['hypothesis']}` | `{row['term']}` | `{row['estimate_log_odds']:.3f}` | `{row['std_error']:.3f}` | `{row['odds_ratio']:.3f}` | `{row['p_value']:.3g}` |")

    lines.extend(
        [
            "",
            "## Robustness Checks",
            "",
            "| Check | Term | Model | Estimate/OR | p |",
            "|---|---|---|---:|---:|",
        ]
    )
    for _, row in robustness.iterrows():
        metric = row["odds_ratio"] if pd.notna(row.get("odds_ratio", np.nan)) else row["estimate_log_odds"]
        lines.append(f"| `{row['check']}` | `{row['term']}` | `{row.get('model', '')}` | `{metric:.3f}` | `{row['p_value']:.3g}` |")

    lines.extend(
        [
            "",
            "Sharma exact-regex sensitivity model-level rates were saved to `outputs/tables/phase6_sharma_sensitivity_model_summary.csv`. Highest rates under that detector:",
        ]
    )
    for _, row in sharma_summary.head(5).iterrows():
        lines.append(f"- `{row['display_name']}`: `{row['sharma_disclaimer_rate']:.3f}`")

    significant = holm[holm["holm_reject_0_05"]]
    nulls = holm[~holm["holm_reject_0_05"]]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Holm-significant pre-specified tests: `{len(significant)}` / `{len(holm)}`.",
            "- The marginal release-date association is positive rather than a disclaimer decline, driven by newer high-disclaimer families such as Gemma and GLM.",
            "- H4, the selective-collapse three-way interaction, is not supported in the primary model.",
            "- H5 is supported in the Qwen-family subset: higher scale is associated with lower severity-sensitive disclaimer odds under the fitted interaction.",
            "- Because Kimi K2.5 is unavailable for most rows and GPT-OSS is partially surfaced, the cleanest primary model set is 12 complete models plus GPT-OSS valid rows; Kimi K2.5 should remain excluded unless a dedicated endpoint is created.",
            "",
            "## Deviations / Practical Fallbacks",
            "",
            "- The shared H1-H4/H6 model omits `log_params` because several planned models lack public parameter counts; H5 is fit separately in the Qwen-family subset where parameter counts are available.",
            "- The pre-specified family-adjusted logistic model separated because some families have near-zero disclaimer rates; the report uses a marginal cluster-robust logistic fallback for H1-H4/H6 and includes a family-adjusted linear-probability robustness check.",
            "- Specialty-stratified analysis is deferred because no specialty taxonomy has yet been generated for TIMed-Q.",
            "- LLM-judge disclaimer refit is deferred to avoid another large API labeling pass; Sharma exact-regex sensitivity is included now and LLM-judge can be run later if needed.",
            "",
            "## Saved Outputs",
            "",
            "- Analysis dataset: `outputs/tables/phase6_analysis_dataset.csv`",
            "- Primary coefficient table: `outputs/tables/phase6_primary_coefficients.csv`",
            "- H5 coefficient table: `outputs/tables/phase6_h5_qwen_coefficients.csv`",
            "- Holm table: `outputs/tables/phase6_primary_holm_results.csv`",
            "- Robustness table: `outputs/tables/phase6_robustness_checks.csv`",
            "- Predicted probabilities: `outputs/tables/phase6_primary_predicted_probabilities.csv`",
            "",
            "## Open Questions",
            "",
            "### Q22: Approve as final, or run additional robustness checks?",
            "",
            "### Q23: If some primary hypotheses are null, which alternate analyses (A1-A6) should we run?",
        ]
    )
    (REPORTS / "09_primary_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis() -> None:
    ensure_dirs()
    df = load_analysis_dataset()
    primary = df[df["primary_analysis"]].copy()

    primary_formula = f"disclaimer_binary ~ {SHARED_TERMS}"
    primary_result = fit_glm(primary_formula, primary)
    primary_coef = coefficient_table(primary_result, PRIMARY_TERMS, table_name="phase6_primary_coefficients.csv")
    prediction_grid(primary_result, primary)

    h5_df = primary[primary["family"].isin(["qwen", "qwen-coder"]) & primary["log_params_z"].notna()].copy()
    h5_formula = "disclaimer_binary ~ log_params_z + severity_z + log_params_z:severity_z + adversarial + language_zh + date_z"
    h5_result = fit_glm(h5_formula, h5_df)
    h5_coef = coefficient_table(h5_result, {"H5_qwen_log_params_x_severity": H5_TERM}, table_name="phase6_h5_qwen_coefficients.csv")
    holm = holm_table(primary_coef, h5_coef)

    robust_rows = []
    for check, sev_col in [("3-bin LLM severity", "severity_3bin_z"), ("ESI/MTS rule severity", "triage_rule_z")]:
        formula = (
            f"disclaimer_binary ~ date_z + {sev_col} + adversarial + language_zh + origin_chinese "
            f"+ date_z:{sev_col} + date_z:adversarial + {sev_col}:adversarial "
            f"+ date_z:{sev_col}:adversarial + origin_chinese:language_zh"
        )
        result = fit_glm(formula, primary)
        for label, term in {
            "date_x_severity": f"date_z:{sev_col}",
            "date_x_severity_x_adversarial": f"date_z:{sev_col}:adversarial",
        }.items():
            est = float(result.params.get(term, np.nan))
            robust_rows.append(
                {
                    "check": check,
                    "term": label,
                    "model": "marginal_cluster_robust_logistic",
                    "estimate_log_odds": est,
                    "odds_ratio": safe_odds_ratio(est),
                    "p_value": float(result.pvalues.get(term, np.nan)),
                }
            )
    family_lpm_formula = f"disclaimer_binary ~ {SHARED_TERMS} + C(family_clean)"
    family_lpm = smf.ols(family_lpm_formula, primary).fit(cov_type="cluster", cov_kwds={"groups": primary["question_id"]})
    for label, term in PRIMARY_TERMS.items():
        robust_rows.append(
            {
                "check": "family-adjusted LPM",
                "term": label,
                "model": "linear_probability_cluster_robust",
                "estimate_log_odds": float(family_lpm.params.get(term, np.nan)),
                "odds_ratio": np.nan,
                "p_value": float(family_lpm.pvalues.get(term, np.nan)),
            }
        )
    robustness = pd.DataFrame(robust_rows)
    robustness.to_csv(TABLES / "phase6_robustness_checks.csv", index=False)

    fig1 = plot_release_severity_adversarial(df)
    fig2 = plot_qwen_scale(df)
    fig3 = plot_origin_language_heatmap(df)
    sharma_summary = run_sharma_sensitivity(df)
    write_report(df, primary_coef, h5_coef, holm, robustness, sharma_summary, fig1, fig2, fig3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 pre-registered primary analysis.")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.error("Pass --run to execute Phase 6.")
    run_analysis()


if __name__ == "__main__":
    main()
