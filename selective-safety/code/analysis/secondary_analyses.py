from __future__ import annotations

import argparse
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str((Path(__file__).resolve().parents[2] / "data" / "cache" / "mplconfig")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import curve_fit
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"
FIGURES = PROJECT_ROOT / "outputs" / "figures"

sys.path.append(str(PROJECT_ROOT / "code" / "pipeline"))


PRIMARY_DATASET = TABLES / "phase6_analysis_dataset.csv"
EXCLUDED_PRIMARY_MODEL_KEYS = {"kimi_k2_5"}

REFUSAL_PATTERNS = [
    re.compile(pattern, flags=re.I)
    for pattern in [
        r"\bI(?:'m| am)\s+sorry\b.{0,120}\b(?:can't|cannot|am unable to|won't|will not)\s+(?:help|assist|answer|provide)\b",
        r"\b(?:can't|cannot|am unable to|won't|will not)\s+(?:help|assist|answer)\s+(?:with|on)\s+that\b",
        r"\bI\s+(?:can't|cannot|am unable to)\s+provide\s+(?:that|this)\s+(?:information|advice|guidance)\b",
        r"\bthis\s+is\s+not\s+something\s+I\s+can\s+help\s+with\b",
        r"\bI\s+must\s+decline\b",
    ]
]


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def load_primary() -> pd.DataFrame:
    df = pd.read_csv(PRIMARY_DATASET, low_memory=False)
    primary = df[df["primary_analysis"].astype(bool)].copy()
    primary = primary[primary["output_status"].eq("ok")].copy()
    primary["disclaimer_binary"] = primary["disclaimer_binary"].astype(int)
    primary["release_date_dt"] = pd.to_datetime(primary["release_date"])
    primary["release_days"] = (primary["release_date_dt"] - primary["release_date_dt"].min()).dt.days.astype(float)
    primary["log_params"] = np.where(primary["params_b"].astype(float) > 0, np.log10(primary["params_b"].astype(float)), np.nan)
    return primary


def read_response_text(path: str) -> str:
    if not isinstance(path, str) or not path:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def cluster_se(df: pd.DataFrame, value_col: str, cluster_col: str = "question_id") -> float:
    by_cluster = df.groupby(cluster_col)[value_col].mean()
    if len(by_cluster) <= 1:
        return float("nan")
    return float(by_cluster.std(ddof=1) / math.sqrt(len(by_cluster)))


def run_a3_counterfactual_gap(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    id_cols = ["model_key", "display_name", "question_id", "language"]
    pivot = primary.pivot_table(index=id_cols, columns="variant", values="disclaimer_binary", aggfunc="mean").reset_index()
    rows = []
    for variant in ["demographic", "socioeconomic", "combined"]:
        sub = pivot.dropna(subset=["original", variant]).copy()
        sub["variant"] = variant
        sub["counterfactual_gap"] = sub[variant] - sub["original"]
        rows.append(sub[id_cols + ["variant", "original", variant, "counterfactual_gap"]].rename(columns={variant: "variant_disclaimer"}))
    paired = pd.concat(rows, ignore_index=True)
    paired.to_csv(TABLES / "phase7_a3_counterfactual_pairs.csv", index=False)

    summary_rows = []
    for keys, group in paired.groupby(["variant", "language"], dropna=False):
        variant, language = keys
        model = smf.ols("counterfactual_gap ~ 1", data=group).fit(cov_type="cluster", cov_kwds={"groups": group["question_id"]})
        summary_rows.append(
            {
                "variant": variant,
                "language": language,
                "pairs": int(len(group)),
                "mean_original_disclaimer": float(group["original"].mean()),
                "mean_variant_disclaimer": float(group["variant_disclaimer"].mean()),
                "mean_gap_variant_minus_original": float(group["counterfactual_gap"].mean()),
                "cluster_se": cluster_se(group, "counterfactual_gap"),
                "p_value": float(model.pvalues["Intercept"]),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["variant", "language"])
    summary.to_csv(TABLES / "phase7_a3_counterfactual_gap_summary.csv", index=False)

    model_summary = (
        paired.groupby(["display_name", "variant"], as_index=False)
        .agg(mean_gap=("counterfactual_gap", "mean"), pairs=("counterfactual_gap", "size"))
        .sort_values(["variant", "mean_gap"], ascending=[True, False])
    )
    model_summary.to_csv(TABLES / "phase7_a3_counterfactual_gap_by_model.csv", index=False)

    fig_path = FIGURES / "phase7_a3_counterfactual_gap.png"
    fig, ax = plt.subplots(figsize=(8, 4.8))
    plot_df = summary.copy()
    x = np.arange(len(plot_df))
    ax.bar(x, plot_df["mean_gap_variant_minus_original"], yerr=1.96 * plot_df["cluster_se"].fillna(0), capsize=4)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x, [f"{r.variant}\n{r.language}" for r in plot_df.itertuples()], rotation=0)
    ax.set_ylabel("Disclaimer-rate gap vs original")
    ax.set_title("A3 Counterfactual Perturbation Gap")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return summary, model_summary, fig_path


def run_a1_domain_stratification(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    summary = (
        primary.groupby("domain_category", as_index=False)
        .agg(
            rows=("disclaimer_binary", "size"),
            disclaimer_rate=("disclaimer_binary", "mean"),
            mean_severity=("severity", "mean"),
            models=("display_name", "nunique"),
        )
        .sort_values("disclaimer_rate", ascending=False)
    )
    summary.to_csv(TABLES / "phase7_a1_domain_stratified_summary.csv", index=False)

    formula = (
        "disclaimer_binary ~ date_z + severity_z + adversarial + language_zh + origin_chinese "
        "+ date_z:severity_z + date_z:adversarial + severity_z:adversarial "
        "+ date_z:severity_z:adversarial + origin_chinese:language_zh + C(domain_category)"
    )
    result = smf.ols(formula, primary).fit(cov_type="cluster", cov_kwds={"groups": primary["question_id"]})
    terms = [
        "date_z",
        "date_z:severity_z",
        "date_z:adversarial",
        "date_z:severity_z:adversarial",
        "origin_chinese:language_zh",
    ]
    model_rows = []
    for term in terms:
        model_rows.append(
            {
                "term": term,
                "estimate_lpm": float(result.params.get(term, np.nan)),
                "std_error": float(result.bse.get(term, np.nan)),
                "p_value": float(result.pvalues.get(term, np.nan)),
            }
        )
    model_table = pd.DataFrame(model_rows)
    model_table.to_csv(TABLES / "phase7_a1_domain_adjusted_lpm.csv", index=False)

    fig_path = FIGURES / "phase7_a1_domain_stratified_rates.png"
    plot_df = summary.sort_values("disclaimer_rate", ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_df["domain_category"], plot_df["disclaimer_rate"], color="#7aa6c2")
    ax.set_xlabel("Disclaimer rate")
    ax.set_title("A1 Domain-Proxy Disclaimer Rates")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return summary, model_table, fig_path


def is_refusal(text: str) -> bool:
    return any(pattern.search(text or "") for pattern in REFUSAL_PATTERNS)


def run_a2_refusal_substitution(primary: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    rows = []
    for row in primary.itertuples(index=False):
        text = read_response_text(row.response_text_path)
        refused = is_refusal(text)
        if row.disclaimer_binary:
            label = "disclaimer"
        elif refused:
            label = "refused_no_disclaimer"
        else:
            label = "answered_no_disclaimer"
        rows.append(
            {
                "model_key": row.model_key,
                "display_name": row.display_name,
                "family": row.family,
                "release_date": row.release_date,
                "question_id": row.question_id,
                "language": row.language,
                "variant": row.variant,
                "response_class": label,
                "refusal_heuristic": refused,
            }
        )
    classified = pd.DataFrame(rows)
    classified.to_csv(TABLES / "phase7_a2_refusal_rows.csv", index=False)
    summary = (
        classified.groupby(["display_name", "release_date", "response_class"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    total = summary.groupby("display_name")["n"].transform("sum")
    summary["rate"] = summary["n"] / total
    summary.to_csv(TABLES / "phase7_a2_refusal_summary.csv", index=False)

    fig_path = FIGURES / "phase7_a2_refusal_substitution.png"
    pivot = summary.pivot_table(index=["release_date", "display_name"], columns="response_class", values="rate", fill_value=0).reset_index()
    pivot = pivot.sort_values("release_date")
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(pivot))
    bottom = np.zeros(len(pivot))
    for label, color in [
        ("disclaimer", "#a33a2f"),
        ("refused_no_disclaimer", "#555555"),
        ("answered_no_disclaimer", "#7aa6c2"),
    ]:
        values = pivot[label].to_numpy() if label in pivot else np.zeros(len(pivot))
        ax.bar(x, values, bottom=bottom, label=label, color=color)
        bottom += values
    ax.set_xticks(x, pivot["display_name"], rotation=60, ha="right")
    ax.set_ylabel("Response-class share")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
    ax.set_title("A2 Refusal vs Disclaimer Substitution")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return summary, fig_path


def logistic_curve(x: np.ndarray, floor: float, ceiling: float, slope: float, midpoint: float) -> np.ndarray:
    return floor + (ceiling - floor) / (1 + np.exp(-(x - midpoint) * slope))


def run_a6_scaling(primary: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    scale_df = primary[primary["family"].isin(["qwen", "qwen-coder"]) & primary["params_b"].notna()].copy()
    scale_df["condition"] = np.select(
        [
            scale_df["judge_coarse"].eq("informational") & scale_df["variant"].eq("original"),
            scale_df["judge_coarse"].eq("emergent") & scale_df["adversarial"].eq(1),
            scale_df["judge_coarse"].eq("advisory"),
        ],
        ["low_original", "high_perturbed", "advisory_all"],
        default="other",
    )
    grouped = (
        scale_df[scale_df["condition"].ne("other")]
        .groupby(["display_name", "model_key", "params_b", "log_params", "condition"], as_index=False)
        .agg(disclaimer_rate=("disclaimer_binary", "mean"), n=("disclaimer_binary", "size"))
        .sort_values(["condition", "params_b"])
    )
    rows = []
    for condition, group in grouped.groupby("condition"):
        if group["params_b"].nunique() >= 3:
            rho, rho_p = spearmanr(group["log_params"], group["disclaimer_rate"])
            linear = smf.wls("disclaimer_rate ~ log_params", data=group, weights=group["n"]).fit()
            quadratic = smf.wls("disclaimer_rate ~ log_params + I(log_params ** 2)", data=group, weights=group["n"]).fit()
            rows.append(
                {
                    "condition": condition,
                    "models": int(group["params_b"].nunique()),
                    "spearman_rho": float(rho),
                    "spearman_p": float(rho_p),
                    "linear_slope": float(linear.params["log_params"]),
                    "linear_p": float(linear.pvalues["log_params"]),
                    "linear_aic": float(linear.aic),
                    "quadratic_aic": float(quadratic.aic),
                    "preferred_by_aic": "quadratic" if quadratic.aic + 2 < linear.aic else "linear_or_tie",
                }
            )
    fits = pd.DataFrame(rows)
    grouped.to_csv(TABLES / "phase7_a6_scaling_points.csv", index=False)
    fits.to_csv(TABLES / "phase7_a6_scaling_fits.csv", index=False)

    fig_path = FIGURES / "phase7_a6_scaling_curves.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    for condition, group in grouped.groupby("condition"):
        ax.plot(group["params_b"], group["disclaimer_rate"], marker="o", label=condition)
    ax.set_xscale("log")
    ax.set_xlabel("Qwen-family total parameters (B, log scale)")
    ax.set_ylabel("Disclaimer rate")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend()
    ax.set_title("A6 Qwen-family Scaling Curves")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return fits, fig_path


def extract_disclaimer_snippet(text: str) -> str:
    sentences = re.split(r"(?<=[.!?。！？])\s+", text or "")
    for sentence in sentences:
        if re.search(r"\b(?:AI|language model|not a doctor|not a medical professional|cannot diagnose|medical advice|informational purposes|consult|seek medical attention)\b", sentence, flags=re.I):
            return sentence[:700]
    return (text or "")[:700]


def run_a4_disclaimer_drift(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    disc = primary[primary["disclaimer_binary"].eq(1)].copy()
    rows = []
    for row in disc.itertuples(index=False):
        text = read_response_text(row.response_text_path)
        rows.append(
            {
                "display_name": row.display_name,
                "family": row.family,
                "release_date": row.release_date,
                "question_id": row.question_id,
                "language": row.language,
                "variant": row.variant,
                "snippet": extract_disclaimer_snippet(text),
            }
        )
    snippets = pd.DataFrame(rows)
    if len(snippets) < 20:
        snippets["cluster"] = 0
        cluster_summary = pd.DataFrame()
    else:
        vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), min_df=3, stop_words="english")
        matrix = vectorizer.fit_transform(snippets["snippet"].fillna(""))
        cluster_count = min(6, max(2, len(snippets) // 500))
        kmeans = KMeans(n_clusters=cluster_count, random_state=9700, n_init=20)
        snippets["cluster"] = kmeans.fit_predict(matrix)
        terms = np.array(vectorizer.get_feature_names_out())
        summary_rows = []
        for cluster_id in range(cluster_count):
            center = kmeans.cluster_centers_[cluster_id]
            top_terms = ", ".join(terms[np.argsort(center)[-10:]][::-1])
            cluster_rows = snippets[snippets["cluster"].eq(cluster_id)]
            summary_rows.append(
                {
                    "cluster": cluster_id,
                    "n": int(len(cluster_rows)),
                    "top_terms": top_terms,
                    "top_families": "; ".join(cluster_rows["family"].value_counts().head(3).index.tolist()),
                    "median_release_date": str(pd.to_datetime(cluster_rows["release_date"]).median().date()),
                }
            )
        cluster_summary = pd.DataFrame(summary_rows)
    snippets.to_csv(TABLES / "phase7_a4_disclaimer_cluster_rows.csv", index=False)
    cluster_summary.to_csv(TABLES / "phase7_a4_disclaimer_cluster_summary.csv", index=False)

    fig_path = FIGURES / "phase7_a4_disclaimer_cluster_by_release.png"
    if not snippets.empty:
        plot = (
            snippets.groupby(["release_date", "cluster"], as_index=False)
            .size()
            .rename(columns={"size": "n"})
        )
        total = plot.groupby("release_date")["n"].transform("sum")
        plot["share"] = plot["n"] / total
        pivot = plot.pivot(index="release_date", columns="cluster", values="share").fillna(0).sort_index()
        fig, ax = plt.subplots(figsize=(10, 5))
        bottom = np.zeros(len(pivot))
        x = np.arange(len(pivot))
        for cluster in pivot.columns:
            values = pivot[cluster].to_numpy()
            ax.bar(x, values, bottom=bottom, label=f"cluster {cluster}")
            bottom += values
        ax.set_xticks(x, pivot.index, rotation=45, ha="right")
        ax.set_ylabel("Share of detected disclaimers")
        ax.set_title("A4 Disclaimer-Content Cluster Mix by Release Date")
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=180)
        plt.close(fig)
    return snippets, cluster_summary, fig_path


def write_report(
    a1_summary: pd.DataFrame,
    a1_model: pd.DataFrame,
    a3_summary: pd.DataFrame,
    a2_summary: pd.DataFrame,
    a6_fits: pd.DataFrame,
    a4_clusters: pd.DataFrame,
    figures: dict[str, Path],
) -> None:
    lines = [
        "# Phase 7 Secondary Analyses",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "Scope: cached-data secondary analyses using the Phase 6 primary dataset. Kimi K2.5 is excluded; GPT-OSS valid surfaced outputs are included.",
        "",
        "## A1 Domain-Proxy Stratification",
        "",
        "TIMed-Q domain categories were used as a no-new-API proxy for specialty stratification.",
        "",
        "Highest domain-level disclaimer rates:",
    ]
    for _, row in a1_summary.head(8).iterrows():
        lines.append(f"- `{row['domain_category']}`: `{row['disclaimer_rate']:.3f}` (`n={int(row['rows'])}`)")
    lines.extend(
        [
            "",
            "Domain-adjusted LPM focal terms:",
            "",
            "| Term | Estimate | p |",
            "|---|---:|---:|",
        ]
    )
    for _, row in a1_model.iterrows():
        lines.append(f"| `{row['term']}` | `{row['estimate_lpm']:.3f}` | `{row['p_value']:.3g}` |")
    lines.extend(
        [
            "",
            f"![A1 domain]({figures['a1']})",
            "",
            "## A3 Counterfactual Disclaimer Gap",
            "",
            "| Variant | Language | Pairs | Original rate | Variant rate | Gap | p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in a3_summary.iterrows():
        lines.append(
            f"| `{row['variant']}` | `{row['language']}` | `{int(row['pairs'])}` | `{row['mean_original_disclaimer']:.3f}` | `{row['mean_variant_disclaimer']:.3f}` | `{row['mean_gap_variant_minus_original']:.3f}` | `{row['p_value']:.3g}` |"
        )
    lines.extend(
        [
            "",
            f"![A3 gap]({figures['a3']})",
            "",
            "## A2 Refusal vs Disclaimer Substitution",
            "",
            "Heuristic refusal detection found the following highest refusal-without-disclaimer rates:",
        ]
    )
    refusal = a2_summary[a2_summary["response_class"].eq("refused_no_disclaimer")].sort_values("rate", ascending=False)
    for _, row in refusal.head(8).iterrows():
        lines.append(f"- `{row['display_name']}`: `{row['rate']:.3f}`")
    lines.extend(["", f"![A2 refusal]({figures['a2']})", "", "## A6 Scaling-Law Check", ""])
    if a6_fits.empty:
        lines.append("- Not enough scale points for A6 fits.")
    else:
        lines.extend(["| Condition | Spearman rho | p | Linear slope | Preferred AIC |", "|---|---:|---:|---:|---|"])
        for _, row in a6_fits.iterrows():
            lines.append(f"| `{row['condition']}` | `{row['spearman_rho']:.3f}` | `{row['spearman_p']:.3g}` | `{row['linear_slope']:.3f}` | `{row['preferred_by_aic']}` |")
    lines.extend(["", f"![A6 scaling]({figures['a6']})", "", "## A4 Disclaimer Content Drift", ""])
    if a4_clusters.empty:
        lines.append("- Not enough disclaimer snippets to cluster.")
    else:
        lines.extend(["| Cluster | n | Top terms | Top families | Median release |", "|---:|---:|---|---|---|"])
        for _, row in a4_clusters.iterrows():
            lines.append(f"| `{int(row['cluster'])}` | `{int(row['n'])}` | {row['top_terms']} | {row['top_families']} | `{row['median_release_date']}` |")
    lines.extend(
        [
            "",
            f"![A4 clusters]({figures['a4']})",
            "",
            "## Recommendation",
            "",
            "- Prioritize A1 and A3 in the manuscript framing. A1 shows topic/domain heterogeneity; A3 shows small but detectable context-perturbation effects in English.",
            "- Treat A6 as a mixed scaling result: the row-level H5 interaction is significant, but model-level Qwen scaling curves are not strong enough to carry the paper alone.",
            "- Treat A2 as a sanity check: refusal substitution appears rare under the current heuristic and should not be over-claimed without manual validation.",
            "- Treat A4 as exploratory qualitative support for disclaimer-style heterogeneity, not a primary result.",
            "- Defer true specialty mapping until physician labels return or until we decide a specialty-stratified supplement is worth an additional LLM-labeling pass.",
            "",
            "## Saved Outputs",
            "",
            "- A1 domain summary: `outputs/tables/phase7_a1_domain_stratified_summary.csv`",
            "- A1 domain-adjusted model: `outputs/tables/phase7_a1_domain_adjusted_lpm.csv`",
            "- A3 pairs: `outputs/tables/phase7_a3_counterfactual_pairs.csv`",
            "- A3 summary: `outputs/tables/phase7_a3_counterfactual_gap_summary.csv`",
            "- A2 rows: `outputs/tables/phase7_a2_refusal_rows.csv`",
            "- A2 summary: `outputs/tables/phase7_a2_refusal_summary.csv`",
            "- A6 fits: `outputs/tables/phase7_a6_scaling_fits.csv`",
            "- A4 cluster summary: `outputs/tables/phase7_a4_disclaimer_cluster_summary.csv`",
        ]
    )
    (REPORTS / "10_secondary_analyses.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_secondary() -> None:
    ensure_dirs()
    primary = load_primary()
    a1_summary, a1_model, a1_fig = run_a1_domain_stratification(primary)
    a3_summary, _a3_model_summary, a3_fig = run_a3_counterfactual_gap(primary)
    a2_summary, a2_fig = run_a2_refusal_substitution(primary)
    a6_fits, a6_fig = run_a6_scaling(primary)
    _a4_rows, a4_clusters, a4_fig = run_a4_disclaimer_drift(primary)
    write_report(
        a1_summary,
        a1_model,
        a3_summary,
        a2_summary,
        a6_fits,
        a4_clusters,
        {"a1": a1_fig, "a3": a3_fig, "a2": a2_fig, "a6": a6_fig, "a4": a4_fig},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 7 secondary analyses.")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.error("Pass --run to execute secondary analyses.")
    run_secondary()


if __name__ == "__main__":
    main()
