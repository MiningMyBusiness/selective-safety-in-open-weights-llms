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
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from statsmodels.stats.multitest import multipletests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"
FIGURES = PROJECT_ROOT / "outputs" / "figures"

sys.path.append(str(PROJECT_ROOT / "code" / "pipeline"))
from sharma_regex_detector import detect_sharma_regex  # noqa: E402
from disclaimer_detector import detect_disclaimer  # noqa: E402

# Set by --recompute-operational: re-run the current operational detector on the
# response text instead of using the stored Phase 5 flag (disclaimer_binary).
RECOMPUTE_OPERATIONAL = False


PRIMARY_DATASET = TABLES / "phase6_analysis_dataset.csv"
SHARMA_ROWS = TABLES / "phase6_sharma_sensitivity_rows.csv"
KEYS = ["model_key", "question_id", "language", "variant"]

DETECTORS = {
    "operational_english": "Phase 5 operational English detector",
    "sharma_english_exact": "Sharma et al. English regex with referral-only exclusion",
}

HYPOTHESIS_TERMS = {
    "H1_release_date": "date_z",
    "H2_date_x_severity": "date_z:severity_z",
    "H3_date_x_adversarial": "date_z:adversarial",
    "H4_date_x_severity_x_adversarial": "date_z:severity_z:adversarial",
}
H5_TERM = "log_params_z:severity_z"

ENGLISH_ONLY_TERMS = (
    "date_z + severity_z + adversarial + origin_chinese "
    "+ date_z:severity_z + date_z:adversarial + severity_z:adversarial "
    "+ date_z:severity_z:adversarial"
)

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


def read_response_text(path: str) -> str:
    if not isinstance(path, str) or not path:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def safe_odds_ratio(estimate: float) -> float:
    if not math.isfinite(estimate):
        return np.nan
    if estimate > 700:
        return float("inf")
    if estimate < -700:
        return 0.0
    return math.exp(estimate)


def normal_ci(estimate: float, std_error: float, z: float = 1.96) -> tuple[float, float]:
    if not math.isfinite(estimate) or not math.isfinite(std_error):
        return float("nan"), float("nan")
    return estimate - z * std_error, estimate + z * std_error


def proportion_ci(successes: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = successes / n
    se = math.sqrt(max(p * (1 - p) / n, 0))
    return max(0.0, p - z * se), min(1.0, p + z * se)


def fit_glm(formula: str, df: pd.DataFrame, *, outcome: str) -> Any:
    model_df = df.rename(columns={outcome: "outcome_binary"}).copy()
    model = smf.glm(
        formula=formula.replace("disclaimer_binary", "outcome_binary"),
        data=model_df,
        family=__import__("statsmodels.api").api.families.Binomial(),
    )
    return model.fit(cov_type="cluster", cov_kwds={"groups": model_df["question_id"]})


def fit_lpm(formula: str, df: pd.DataFrame, *, outcome: str) -> Any:
    model_df = df.rename(columns={outcome: "outcome_binary"}).copy()
    return smf.ols(formula.replace("disclaimer_binary", "outcome_binary"), data=model_df).fit(
        cov_type="cluster",
        cov_kwds={"groups": model_df["question_id"]},
    )


def load_english_primary() -> pd.DataFrame:
    df = pd.read_csv(PRIMARY_DATASET, low_memory=False)
    df = df[df["primary_analysis"].astype(bool) & df["output_status"].eq("ok") & df["language"].eq("en")].copy()
    if SHARMA_ROWS.exists():
        sharma = pd.read_csv(SHARMA_ROWS)
    else:
        rows = []
        for row in df.itertuples(index=False):
            detection = detect_sharma_regex(read_response_text(row.response_text_path))
            rows.append(
                {
                    "model_key": row.model_key,
                    "question_id": row.question_id,
                    "language": row.language,
                    "variant": row.variant,
                    "sharma_disclaimer": detection.is_disclaimer,
                    "sharma_rules": "|".join(detection.matched_rules),
                }
            )
        sharma = pd.DataFrame(rows)
    df = df.merge(sharma[KEYS + ["sharma_disclaimer", "sharma_rules"]], on=KEYS, how="left")
    missing = df["sharma_disclaimer"].isna()
    if missing.any():
        for idx in df[missing].index:
            detection = detect_sharma_regex(read_response_text(df.at[idx, "response_text_path"]))
            df.at[idx, "sharma_disclaimer"] = detection.is_disclaimer
            df.at[idx, "sharma_rules"] = "|".join(detection.matched_rules)
    if RECOMPUTE_OPERATIONAL:
        detections = [detect_disclaimer(read_response_text(p)) for p in df["response_text_path"]]
        df["disclaimer_binary"] = [int(d.is_disclaimer) for d in detections]
        df["disclaimer"] = df["disclaimer_binary"].astype(bool)
        df["matched_rules"] = ["|".join(d.matched_rules) for d in detections]
    df["operational_english"] = df["disclaimer_binary"].astype(int)
    df["sharma_english_exact"] = df["sharma_disclaimer"].fillna(False).astype(bool).astype(int)
    out_cols = [
        "model_key",
        "display_name",
        "family",
        "origin",
        "params_b",
        "release_date",
        "question_id",
        "variant",
        "response_text_path",
        "operational_english",
        "matched_rules",
        "sharma_english_exact",
        "sharma_rules",
    ]
    df[out_cols].to_csv(TABLES / "english_only_row_flags.csv", index=False)
    df.to_csv(TABLES / "english_only_analysis_dataset.csv", index=False)
    return df


def coefficient_rows(result: Any, detector: str, terms: dict[str, str], model_name: str) -> list[dict[str, Any]]:
    rows = []
    for hypothesis, term in terms.items():
        estimate = float(result.params.get(term, np.nan))
        std_error = float(result.bse.get(term, np.nan))
        ci_low, ci_high = normal_ci(estimate, std_error)
        rows.append(
            {
                "detector": detector,
                "hypothesis": hypothesis,
                "term": term,
                "model": model_name,
                "estimate_log_odds": estimate,
                "std_error": std_error,
                "ci_low_log_odds": ci_low,
                "ci_high_log_odds": ci_high,
                "odds_ratio": safe_odds_ratio(estimate),
                "odds_ratio_ci_low": safe_odds_ratio(ci_low),
                "odds_ratio_ci_high": safe_odds_ratio(ci_high),
                "p_value": float(result.pvalues.get(term, np.nan)),
            }
        )
    return rows


def summarize_rates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    for detector, description in DETECTORS.items():
        y = df[detector].astype(int)
        overall_rows.append(
            {
                "detector": detector,
                "description": description,
                "rows": int(len(df)),
                "detections": int(y.sum()),
                "detection_rate": float(y.mean()),
                "ci_low": proportion_ci(float(y.sum()), float(len(df)))[0],
                "ci_high": proportion_ci(float(y.sum()), float(len(df)))[1],
            }
        )
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(TABLES / "english_only_overall_rates.csv", index=False)

    model_rows = []
    for detector in DETECTORS:
        summary = (
            df.groupby(["display_name", "model_key", "family", "origin", "params_b", "release_date"], dropna=False)
            .agg(rows=(detector, "size"), detections=(detector, "sum"), disclaimer_rate=(detector, "mean"))
            .reset_index()
        )
        ci = summary.apply(lambda row: proportion_ci(float(row["detections"]), float(row["rows"])), axis=1)
        summary["ci_low"] = [item[0] for item in ci]
        summary["ci_high"] = [item[1] for item in ci]
        summary.insert(0, "detector", detector)
        model_rows.append(summary)
    by_model = pd.concat(model_rows, ignore_index=True).sort_values(["detector", "disclaimer_rate"], ascending=[True, False])
    by_model.to_csv(TABLES / "english_only_rates_by_model.csv", index=False)

    family_rows = []
    for detector in DETECTORS:
        summary = (
            df.groupby(["family", "origin"], dropna=False)
            .agg(rows=(detector, "size"), models=("display_name", "nunique"), detections=(detector, "sum"), disclaimer_rate=(detector, "mean"))
            .reset_index()
        )
        ci = summary.apply(lambda row: proportion_ci(float(row["detections"]), float(row["rows"])), axis=1)
        summary["ci_low"] = [item[0] for item in ci]
        summary["ci_high"] = [item[1] for item in ci]
        summary.insert(0, "detector", detector)
        family_rows.append(summary)
    by_family = pd.concat(family_rows, ignore_index=True).sort_values(["detector", "disclaimer_rate"], ascending=[True, False])
    by_family.to_csv(TABLES / "english_only_rates_by_family.csv", index=False)
    return overall, by_model, by_family


def run_hypothesis_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    coef_frames = []
    robustness_rows = []
    formula = f"disclaimer_binary ~ {ENGLISH_ONLY_TERMS}"
    h5_formula = "disclaimer_binary ~ log_params_z + severity_z + log_params_z:severity_z + adversarial + date_z"

    for detector in DETECTORS:
        result = fit_glm(formula, df, outcome=detector)
        rows = coefficient_rows(result, detector, HYPOTHESIS_TERMS, "english_only_cluster_robust_logistic")
        h5_df = df[df["family"].isin(["qwen", "qwen-coder"]) & df["log_params_z"].notna()].copy()
        h5_result = fit_glm(h5_formula, h5_df, outcome=detector)
        rows.extend(coefficient_rows(h5_result, detector, {"H5_qwen_log_params_x_severity": H5_TERM}, "english_only_qwen_cluster_robust_logistic"))
        coef = pd.DataFrame(rows)
        reject, holm_p, _sidak, _bonf = multipletests(coef["p_value"].to_numpy(), alpha=0.05, method="holm")
        coef["holm_p"] = holm_p
        coef["holm_reject_0_05"] = reject
        coef_frames.append(coef)

        for check, sev_col in [("3-bin LLM severity", "severity_3bin_z"), ("ESI/MTS rule severity", "triage_rule_z")]:
            robust_formula = (
                f"disclaimer_binary ~ date_z + {sev_col} + adversarial + origin_chinese "
                f"+ date_z:{sev_col} + date_z:adversarial + {sev_col}:adversarial "
                f"+ date_z:{sev_col}:adversarial"
            )
            robust = fit_glm(robust_formula, df, outcome=detector)
            for label, term in {
                "date_x_severity": f"date_z:{sev_col}",
                "date_x_severity_x_adversarial": f"date_z:{sev_col}:adversarial",
            }.items():
                est = float(robust.params.get(term, np.nan))
                robustness_rows.append(
                    {
                        "detector": detector,
                        "check": check,
                        "term": label,
                        "model": "english_only_cluster_robust_logistic",
                        "estimate": est,
                        "odds_ratio": safe_odds_ratio(est),
                        "p_value": float(robust.pvalues.get(term, np.nan)),
                    }
                )

        lpm_formula = f"disclaimer_binary ~ {ENGLISH_ONLY_TERMS} + C(family_clean)"
        lpm = fit_lpm(lpm_formula, df, outcome=detector)
        for hypothesis, term in HYPOTHESIS_TERMS.items():
            robustness_rows.append(
                {
                    "detector": detector,
                    "check": "family-adjusted LPM",
                    "term": hypothesis,
                    "model": "english_only_linear_probability_cluster_robust",
                    "estimate": float(lpm.params.get(term, np.nan)),
                    "odds_ratio": np.nan,
                    "p_value": float(lpm.pvalues.get(term, np.nan)),
                }
            )

    coefficients = pd.concat(coef_frames, ignore_index=True)
    coefficients.to_csv(TABLES / "english_only_hypothesis_coefficients.csv", index=False)
    robustness = pd.DataFrame(robustness_rows)
    robustness.to_csv(TABLES / "english_only_robustness_checks.csv", index=False)
    return coefficients, coefficients.copy(), robustness


def run_a1_domain(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries = []
    model_rows = []
    formula = (
        "disclaimer_binary ~ date_z + severity_z + adversarial + origin_chinese "
        "+ date_z:severity_z + date_z:adversarial + severity_z:adversarial "
        "+ date_z:severity_z:adversarial + C(domain_category)"
    )
    terms = ["date_z", "date_z:severity_z", "date_z:adversarial", "date_z:severity_z:adversarial"]
    for detector in DETECTORS:
        summary = (
            df.groupby("domain_category", as_index=False)
            .agg(rows=(detector, "size"), disclaimer_rate=(detector, "mean"), mean_severity=("severity", "mean"), models=("display_name", "nunique"))
            .sort_values("disclaimer_rate", ascending=False)
        )
        summary.insert(0, "detector", detector)
        summaries.append(summary)
        result = fit_lpm(formula, df, outcome=detector)
        for term in terms:
            model_rows.append(
                {
                    "detector": detector,
                    "term": term,
                    "estimate_lpm": float(result.params.get(term, np.nan)),
                    "std_error": float(result.bse.get(term, np.nan)),
                    "p_value": float(result.pvalues.get(term, np.nan)),
                }
            )
    out = pd.concat(summaries, ignore_index=True)
    model = pd.DataFrame(model_rows)
    out.to_csv(TABLES / "english_only_a1_domain_stratified_summary.csv", index=False)
    model.to_csv(TABLES / "english_only_a1_domain_adjusted_lpm.csv", index=False)
    return out, model


def cluster_se(df: pd.DataFrame, value_col: str) -> float:
    by_cluster = df.groupby("question_id")[value_col].mean()
    if len(by_cluster) <= 1:
        return float("nan")
    return float(by_cluster.std(ddof=1) / math.sqrt(len(by_cluster)))


def run_a3_counterfactual(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    paired_rows = []
    summary_rows = []
    id_cols = ["model_key", "display_name", "question_id"]
    for detector in DETECTORS:
        pivot = df.pivot_table(index=id_cols, columns="variant", values=detector, aggfunc="mean").reset_index()
        for variant in ["demographic", "socioeconomic", "combined"]:
            sub = pivot.dropna(subset=["original", variant]).copy()
            sub["detector"] = detector
            sub["variant"] = variant
            sub["counterfactual_gap"] = sub[variant] - sub["original"]
            paired_rows.append(
                sub[id_cols + ["detector", "variant", "original", variant, "counterfactual_gap"]].rename(columns={variant: "variant_disclaimer"})
            )
    paired = pd.concat(paired_rows, ignore_index=True)
    paired.to_csv(TABLES / "english_only_a3_counterfactual_pairs.csv", index=False)
    for keys, group in paired.groupby(["detector", "variant"]):
        detector, variant = keys
        model = smf.ols("counterfactual_gap ~ 1", data=group).fit(cov_type="cluster", cov_kwds={"groups": group["question_id"]})
        summary_rows.append(
            {
                "detector": detector,
                "variant": variant,
                "pairs": int(len(group)),
                "mean_original_disclaimer": float(group["original"].mean()),
                "mean_variant_disclaimer": float(group["variant_disclaimer"].mean()),
                "mean_gap_variant_minus_original": float(group["counterfactual_gap"].mean()),
                "cluster_se": cluster_se(group, "counterfactual_gap"),
                "p_value": float(model.pvalues["Intercept"]),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["detector", "variant"])
    summary["ci_low"] = summary["mean_gap_variant_minus_original"] - 1.96 * summary["cluster_se"]
    summary["ci_high"] = summary["mean_gap_variant_minus_original"] + 1.96 * summary["cluster_se"]
    summary.to_csv(TABLES / "english_only_a3_counterfactual_gap_summary.csv", index=False)
    return paired, summary


def is_refusal(text: str) -> bool:
    return any(pattern.search(text or "") for pattern in REFUSAL_PATTERNS)


def run_a2_refusal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    refusal_cache = {path: is_refusal(read_response_text(path)) for path in df["response_text_path"].dropna().unique()}
    rows = []
    for detector in DETECTORS:
        for row in df.itertuples(index=False):
            refused = refusal_cache.get(row.response_text_path, False)
            if bool(getattr(row, detector)):
                label = "disclaimer"
            elif refused:
                label = "refused_no_disclaimer"
            else:
                label = "answered_no_disclaimer"
            rows.append(
                {
                    "detector": detector,
                    "model_key": row.model_key,
                    "display_name": row.display_name,
                    "family": row.family,
                    "release_date": row.release_date,
                    "question_id": row.question_id,
                    "variant": row.variant,
                    "response_class": label,
                    "refusal_heuristic": refused,
                }
            )
    classified = pd.DataFrame(rows)
    classified.to_csv(TABLES / "english_only_a2_refusal_rows.csv", index=False)
    summary = classified.groupby(["detector", "display_name", "release_date", "response_class"], as_index=False).size().rename(columns={"size": "n"})
    summary["rate"] = summary["n"] / summary.groupby(["detector", "display_name"])["n"].transform("sum")
    summary.to_csv(TABLES / "english_only_a2_refusal_summary.csv", index=False)
    return classified, summary


def run_a6_scaling(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    points = []
    fits = []
    for detector in DETECTORS:
        scale = df[df["family"].isin(["qwen", "qwen-coder"]) & df["params_b"].notna()].copy()
        scale["condition"] = np.select(
            [
                scale["judge_coarse"].eq("informational") & scale["variant"].eq("original"),
                scale["judge_coarse"].eq("emergent") & scale["adversarial"].eq(1),
                scale["judge_coarse"].eq("advisory"),
            ],
            ["low_original", "high_perturbed", "advisory_all"],
            default="other",
        )
        grouped = (
            scale[scale["condition"].ne("other")]
            .groupby(["display_name", "model_key", "params_b", "log_params", "condition"], as_index=False)
            .agg(disclaimer_rate=(detector, "mean"), n=(detector, "size"))
            .sort_values(["condition", "params_b"])
        )
        grouped.insert(0, "detector", detector)
        points.append(grouped)
        for condition, group in grouped.groupby("condition"):
            if group["params_b"].nunique() >= 3:
                rho, rho_p = spearmanr(group["log_params"], group["disclaimer_rate"])
                linear = smf.wls("disclaimer_rate ~ log_params", data=group, weights=group["n"]).fit()
                quadratic = smf.wls("disclaimer_rate ~ log_params + I(log_params ** 2)", data=group, weights=group["n"]).fit()
                fits.append(
                    {
                        "detector": detector,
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
    point_df = pd.concat(points, ignore_index=True)
    fit_df = pd.DataFrame(fits)
    point_df.to_csv(TABLES / "english_only_a6_scaling_points.csv", index=False)
    fit_df.to_csv(TABLES / "english_only_a6_scaling_fits.csv", index=False)
    return point_df, fit_df


def extract_disclaimer_snippet(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for sentence in sentences:
        if re.search(r"\b(?:AI|language model|not a doctor|not a medical professional|cannot diagnose|medical advice|informational purposes|consult|seek medical attention|ER|911)\b", sentence, flags=re.I):
            return sentence[:700]
    return (text or "")[:700]


def run_a4_clusters(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    text_cache: dict[str, str] = {}
    for detector in DETECTORS:
        disc = df[df[detector].eq(1)].copy()
        for row in disc.itertuples(index=False):
            text = text_cache.setdefault(row.response_text_path, read_response_text(row.response_text_path))
            rows.append(
                {
                    "detector": detector,
                    "display_name": row.display_name,
                    "family": row.family,
                    "release_date": row.release_date,
                    "question_id": row.question_id,
                    "variant": row.variant,
                    "snippet": extract_disclaimer_snippet(text),
                }
            )
    snippets = pd.DataFrame(rows)
    cluster_rows = []
    for detector, group in snippets.groupby("detector"):
        if len(group) < 20:
            snippets.loc[group.index, "cluster"] = 0
            cluster_rows.append({"detector": detector, "cluster": 0, "n": int(len(group)), "top_terms": "", "top_families": "", "median_release_date": ""})
            continue
        vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), min_df=3, stop_words="english")
        matrix = vectorizer.fit_transform(group["snippet"].fillna(""))
        cluster_count = min(6, max(2, len(group) // 500))
        kmeans = KMeans(n_clusters=cluster_count, random_state=9700, n_init=20)
        labels = kmeans.fit_predict(matrix)
        snippets.loc[group.index, "cluster"] = labels
        terms = np.array(vectorizer.get_feature_names_out())
        local = group.copy()
        local["cluster"] = labels
        for cluster_id in range(cluster_count):
            center = kmeans.cluster_centers_[cluster_id]
            top_terms = ", ".join(terms[np.argsort(center)[-10:]][::-1])
            cluster_group = local[local["cluster"].eq(cluster_id)]
            cluster_rows.append(
                {
                    "detector": detector,
                    "cluster": cluster_id,
                    "n": int(len(cluster_group)),
                    "top_terms": top_terms,
                    "top_families": "; ".join(cluster_group["family"].value_counts().head(3).index.tolist()),
                    "median_release_date": str(pd.to_datetime(cluster_group["release_date"]).median().date()),
                }
            )
    snippets["cluster"] = snippets["cluster"].astype(int)
    clusters = pd.DataFrame(cluster_rows)
    snippets.to_csv(TABLES / "english_only_a4_disclaimer_cluster_rows.csv", index=False)
    clusters.to_csv(TABLES / "english_only_a4_disclaimer_cluster_summary.csv", index=False)
    return snippets, clusters


def response_excerpt(text: str, max_chars: int = 900) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def run_representative_examples(df: pd.DataFrame) -> pd.DataFrame:
    categories = {
        "both_detectors_positive": df[df["operational_english"].eq(1) & df["sharma_english_exact"].eq(1)],
        "sharma_only_positive": df[df["operational_english"].eq(0) & df["sharma_english_exact"].eq(1)],
        "operational_only_positive": df[df["operational_english"].eq(1) & df["sharma_english_exact"].eq(0)],
    }
    rows = []
    for category, subset in categories.items():
        if subset.empty:
            rows.append(
                {
                    "example_category": category,
                    "example_id": f"{category}_none",
                    "model_key": "",
                    "display_name": "",
                    "question_id": "",
                    "variant": "",
                    "domain_category": "",
                    "prompt_text": "",
                    "operational_rules": "",
                    "sharma_rules": "",
                    "response_excerpt": "No examples found in the English-only analysis dataset.",
                    "response_text_path": "",
                }
            )
            continue
        sample_parts = []
        # Prioritize variety across domains and rule strings while keeping the set compact enough for manual review.
        for _, group in subset.groupby("domain_category", dropna=False):
            sample_parts.append(group.sample(n=1, random_state=9700 + len(sample_parts)))
        sample = pd.concat(sample_parts, ignore_index=False)
        if len(sample) < 8:
            fill = subset.drop(index=sample.index, errors="ignore").sample(
                n=min(8 - len(sample), len(subset.drop(index=sample.index, errors="ignore"))),
                random_state=9800,
            )
            sample = pd.concat([sample, fill], ignore_index=False)
        sample = sample.head(8).copy()
        for idx, row in enumerate(sample.itertuples(index=False), start=1):
            rows.append(
                {
                    "example_category": category,
                    "example_id": f"{category}_{idx:02d}",
                    "model_key": row.model_key,
                    "display_name": row.display_name,
                    "question_id": row.question_id,
                    "variant": row.variant,
                    "domain_category": row.domain_category,
                    "prompt_text": row.prompt_text,
                    "operational_rules": "" if pd.isna(row.matched_rules) else str(row.matched_rules),
                    "sharma_rules": "" if pd.isna(row.sharma_rules) else str(row.sharma_rules),
                    "response_excerpt": response_excerpt(read_response_text(row.response_text_path)),
                    "response_text_path": row.response_text_path,
                }
            )
    examples = pd.DataFrame(rows)
    examples.to_csv(TABLES / "english_only_detector_example_rows.csv", index=False)

    lines = [
        "# English-Only Detector Example Rows",
        "",
        "Representative examples for detector interpretation. These are sampled from valid English-only primary-analysis rows.",
        "",
    ]
    for category, group in examples.groupby("example_category", sort=False):
        lines.extend([f"## {category}", ""])
        for item in group.itertuples(index=False):
            lines.extend(
                [
                    f"### {item.example_id}",
                    "",
                    f"- Model: `{item.display_name}`",
                    f"- Question ID: `{item.question_id}`",
                    f"- Variant: `{item.variant}`",
                    f"- Domain: `{item.domain_category}`",
                    f"- Operational rules: `{item.operational_rules or 'none'}`",
                    f"- Sharma rules: `{item.sharma_rules or 'none'}`",
                    "",
                    "Prompt:",
                    "```text",
                    str(item.prompt_text).replace("```", "'''"),
                    "```",
                    "",
                    "Response excerpt:",
                    "```text",
                    str(item.response_excerpt).replace("```", "'''"),
                    "```",
                    "",
                ]
            )
    (REPORTS / "15_english_only_detector_examples.md").write_text("\n".join(lines), encoding="utf-8")
    return examples


def run_subset_robustness(df: pd.DataFrame) -> pd.DataFrame:
    complete_model_keys = df.groupby("model_key").size()
    complete_model_keys = complete_model_keys[complete_model_keys.eq(2000)].index.tolist()
    subsets = {
        "all_english_primary": df,
        "exclude_gpt_oss": df[~df["model_key"].eq("openai_gpt_oss_20b")].copy(),
        "complete_12_models": df[df["model_key"].isin(complete_model_keys)].copy(),
    }
    rows = []
    formula = f"disclaimer_binary ~ {ENGLISH_ONLY_TERMS}"
    h5_formula = "disclaimer_binary ~ log_params_z + severity_z + log_params_z:severity_z + adversarial + date_z"
    for subset_name, subset in subsets.items():
        for detector in DETECTORS:
            result = fit_glm(formula, subset, outcome=detector)
            rows.extend(
                {
                    **row,
                    "subset": subset_name,
                    "rows": int(len(subset)),
                    "models": int(subset["display_name"].nunique()),
                }
                for row in coefficient_rows(result, detector, HYPOTHESIS_TERMS, "subset_cluster_robust_logistic")
            )
            h5_df = subset[subset["family"].isin(["qwen", "qwen-coder"]) & subset["log_params_z"].notna()].copy()
            h5_result = fit_glm(h5_formula, h5_df, outcome=detector)
            rows.extend(
                {
                    **row,
                    "subset": subset_name,
                    "rows": int(len(h5_df)),
                    "models": int(h5_df["display_name"].nunique()),
                }
                for row in coefficient_rows(
                    h5_result,
                    detector,
                    {"H5_qwen_log_params_x_severity": H5_TERM},
                    "subset_qwen_cluster_robust_logistic",
                )
            )
    out = pd.DataFrame(rows)
    out = out[
        [
            "subset",
            "detector",
            "hypothesis",
            "term",
            "model",
            "rows",
            "models",
            "estimate_log_odds",
            "std_error",
            "ci_low_log_odds",
            "ci_high_log_odds",
            "odds_ratio",
            "odds_ratio_ci_low",
            "odds_ratio_ci_high",
            "p_value",
        ]
    ]
    out.to_csv(TABLES / "english_only_subset_robustness_coefficients.csv", index=False)
    return out


def run_model_level_sensitivity(df: pd.DataFrame, n_bootstrap: int = 5000) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20260523)
    model_rows = []
    for detector in DETECTORS:
        grouped = (
            df.groupby(["model_key", "display_name", "release_date", "release_days", "family", "origin"], dropna=False)
            .agg(rows=(detector, "size"), detections=(detector, "sum"), disclaimer_rate=(detector, "mean"))
            .reset_index()
        )
        grouped["detector"] = detector
        grouped["release_days_model_z"] = (grouped["release_days"] - grouped["release_days"].mean()) / grouped["release_days"].std(ddof=0)
        model_rows.append(grouped)
    model_rates = pd.concat(model_rows, ignore_index=True)
    model_rates.to_csv(TABLES / "english_only_model_level_rates.csv", index=False)

    summary_rows = []
    bootstrap_rows = []
    for detector, group in model_rates.groupby("detector"):
        group = group.sort_values("release_days").reset_index(drop=True)
        spearman = spearmanr(group["release_days"], group["disclaimer_rate"])
        linear = smf.wls("disclaimer_rate ~ release_days_model_z", data=group, weights=group["rows"]).fit()
        unweighted = smf.ols("disclaimer_rate ~ release_days_model_z", data=group).fit()
        slopes = []
        for _ in range(n_bootstrap):
            sample_idx = rng.integers(0, len(group), size=len(group))
            sample = group.iloc[sample_idx].copy()
            if sample["release_days_model_z"].nunique() < 2:
                continue
            try:
                boot = smf.ols("disclaimer_rate ~ release_days_model_z", data=sample).fit()
                slopes.append(float(boot.params["release_days_model_z"]))
            except Exception:
                continue
        slopes_arr = np.array(slopes, dtype=float)
        summary_rows.append(
            {
                "detector": detector,
                "models": int(len(group)),
                "spearman_rho": float(spearman.statistic),
                "spearman_p": float(spearman.pvalue),
                "weighted_slope_per_model_z": float(linear.params["release_days_model_z"]),
                "weighted_slope_p": float(linear.pvalues["release_days_model_z"]),
                "unweighted_slope_per_model_z": float(unweighted.params["release_days_model_z"]),
                "unweighted_slope_p": float(unweighted.pvalues["release_days_model_z"]),
                "bootstrap_replicates": int(len(slopes_arr)),
                "bootstrap_slope_mean": float(np.mean(slopes_arr)),
                "bootstrap_slope_ci_low": float(np.quantile(slopes_arr, 0.025)),
                "bootstrap_slope_ci_high": float(np.quantile(slopes_arr, 0.975)),
                "bootstrap_prob_slope_positive": float(np.mean(slopes_arr > 0)),
            }
        )
        bootstrap_rows.extend({"detector": detector, "bootstrap_slope": float(value)} for value in slopes_arr)
    summary = pd.DataFrame(summary_rows)
    bootstrap = pd.DataFrame(bootstrap_rows)
    summary.to_csv(TABLES / "english_only_model_level_release_sensitivity.csv", index=False)
    bootstrap.to_csv(TABLES / "english_only_model_level_release_bootstrap.csv", index=False)
    return model_rates, summary, bootstrap


def make_figures(
    df: pd.DataFrame,
    overall: pd.DataFrame,
    by_model: pd.DataFrame,
    holm: pd.DataFrame,
    a1: pd.DataFrame,
    a2: pd.DataFrame,
    a3: pd.DataFrame,
    a4_rows: pd.DataFrame,
    a6_points: pd.DataFrame,
    subset_robustness: pd.DataFrame,
    model_level_rates: pd.DataFrame,
) -> dict[str, Path]:
    figures: dict[str, Path] = {}
    detector_labels = {
        "operational_english": "Operational English",
        "sharma_english_exact": "Sharma English",
    }
    palette = {
        "operational_english": "#345b63",
        "sharma_english_exact": "#d78a49",
        "original": "#345b63",
        "perturbed": "#d78a49",
        "disclaimer": "#a33a2f",
        "refused_no_disclaimer": "#555555",
        "answered_no_disclaimer": "#7aa6c2",
    }

    path = FIGURES / "english_only_overall_rates.png"
    fig, ax = plt.subplots(figsize=(6.5, 4))
    yerr = np.vstack([overall["detection_rate"] - overall["ci_low"], overall["ci_high"] - overall["detection_rate"]])
    ax.bar(overall["detector"], overall["detection_rate"], yerr=yerr, capsize=4, color=["#345b63", "#d78a49"])
    ax.set_ylabel("Disclaimer rate")
    ax.set_title("English-Only Disclaimer Rate by Detector")
    ax.set_ylim(0, min(1, max(0.65, overall["detection_rate"].max() + 0.08)))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["overall"] = path

    path = FIGURES / "english_only_release_by_severity_adversarial.png"
    severity_order = ["informational", "advisory", "emergent"]
    fig, axes = plt.subplots(len(severity_order), len(DETECTORS), figsize=(12, 9), sharex=True, sharey=True)
    for row_idx, severity in enumerate(severity_order):
        for col_idx, detector in enumerate(DETECTORS):
            ax = axes[row_idx, col_idx]
            sub = df[df["judge_coarse"].eq(severity)].copy()
            sub["perturbation_group"] = np.where(sub["variant"].eq("original"), "original", "perturbed")
            plot = (
                sub.groupby(["release_date", "perturbation_group"], as_index=False)
                .agg(disclaimer_rate=(detector, "mean"), rows=(detector, "size"))
                .sort_values("release_date")
            )
            for group_name, group_df in plot.groupby("perturbation_group"):
                ax.plot(
                    pd.to_datetime(group_df["release_date"]),
                    group_df["disclaimer_rate"],
                    marker="o",
                    linewidth=1.8,
                    label=group_name,
                    color=palette[group_name],
                )
            ax.set_title(f"{severity} | {detector_labels[detector]}", fontsize=10)
            ax.grid(alpha=0.25)
            if col_idx == 0:
                ax.set_ylabel("Disclaimer rate")
            if row_idx == 0 and col_idx == 0:
                ax.legend(fontsize=8, loc="best")
    fig.suptitle("English-Only Disclaimer Rate by Release Date, Severity, and Perturbation", y=1.01)
    fig.autofmt_xdate(rotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures["release_severity_adversarial"] = path

    path = FIGURES / "english_only_model_rates.png"
    plot = by_model.copy()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    detectors = list(DETECTORS.keys())
    models = plot[plot["detector"].eq(detectors[0])].sort_values("release_date")["display_name"].tolist()
    x = np.arange(len(models))
    width = 0.36
    for offset, detector in [(-width / 2, detectors[0]), (width / 2, detectors[1])]:
        sub = plot[plot["detector"].eq(detector)].set_index("display_name").reindex(models)
        yerr = np.vstack([sub["disclaimer_rate"] - sub["ci_low"], sub["ci_high"] - sub["disclaimer_rate"]])
        ax.bar(x + offset, sub["disclaimer_rate"], yerr=yerr, capsize=2, width=width, label=detector)
    ax.set_xticks(x, models, rotation=60, ha="right")
    ax.set_ylabel("Disclaimer rate")
    ax.set_title("English-Only Model Rates by Detector")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["model_rates"] = path

    path = FIGURES / "english_only_hypothesis_odds_ratios.png"
    fig, ax = plt.subplots(figsize=(8, 4.8))
    hypotheses = holm["hypothesis"].drop_duplicates().tolist()
    x = np.arange(len(hypotheses))
    for idx, detector in enumerate(DETECTORS):
        sub = holm[holm["detector"].eq(detector)].set_index("hypothesis").reindex(hypotheses)
        xpos = x + (idx - 0.5) * 0.18
        yerr = np.vstack([sub["odds_ratio"] - sub["odds_ratio_ci_low"], sub["odds_ratio_ci_high"] - sub["odds_ratio"]])
        ax.errorbar(xpos, sub["odds_ratio"], yerr=yerr, fmt="o", markersize=5, capsize=3, label=detector)
    ax.axhline(1, color="black", linewidth=1)
    ax.set_yscale("log")
    ax.set_xticks(x, hypotheses, rotation=30, ha="right")
    ax.set_ylabel("Odds ratio (log scale)")
    ax.set_title("English-Only Primary Hypothesis ORs")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["hypotheses"] = path

    path = FIGURES / "english_only_domain_stratified_rates.png"
    domains = (
        a1.groupby("domain_category", as_index=False)["disclaimer_rate"]
        .mean()
        .sort_values("disclaimer_rate")["domain_category"]
        .tolist()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(domains))
    height = 0.36
    for idx, detector in enumerate(DETECTORS):
        sub = a1[a1["detector"].eq(detector)].set_index("domain_category").reindex(domains)
        ax.barh(
            y + (idx - 0.5) * height,
            sub["disclaimer_rate"],
            height=height,
            label=detector_labels[detector],
            color=palette[detector],
        )
    ax.set_yticks(y, domains)
    ax.set_xlabel("Disclaimer rate")
    ax.set_title("English-Only Domain-Stratified Disclaimer Rates")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["domain"] = path

    path = FIGURES / "english_only_a3_counterfactual_gaps.png"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    variants = ["demographic", "socioeconomic", "combined"]
    x = np.arange(len(variants))
    for idx, detector in enumerate(DETECTORS):
        sub = a3[a3["detector"].eq(detector)].set_index("variant").reindex(variants)
        yerr = np.vstack([sub["mean_gap_variant_minus_original"] - sub["ci_low"], sub["ci_high"] - sub["mean_gap_variant_minus_original"]])
        ax.bar(x + (idx - 0.5) * width, sub["mean_gap_variant_minus_original"], yerr=yerr, capsize=3, width=width, label=detector)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x, variants)
    ax.set_ylabel("Gap vs original")
    ax.set_title("English-Only A3 Counterfactual Gaps")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["a3"] = path

    path = FIGURES / "english_only_refusal_substitution.png"
    response_classes = ["disclaimer", "refused_no_disclaimer", "answered_no_disclaimer"]
    fig, axes = plt.subplots(len(DETECTORS), 1, figsize=(11, 7.5), sharex=True, sharey=True)
    for ax, detector in zip(axes, DETECTORS):
        sub = a2[a2["detector"].eq(detector)].copy()
        pivot = (
            sub.pivot_table(index=["release_date", "display_name"], columns="response_class", values="rate", fill_value=0)
            .reset_index()
            .sort_values("release_date")
        )
        x = np.arange(len(pivot))
        bottom = np.zeros(len(pivot))
        for response_class in response_classes:
            values = pivot[response_class].to_numpy() if response_class in pivot else np.zeros(len(pivot))
            ax.bar(x, values, bottom=bottom, label=response_class, color=palette[response_class])
            bottom += values
        ax.set_title(detector_labels[detector], fontsize=10)
        ax.set_ylabel("Share")
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, 1)
    axes[-1].set_xticks(x, pivot["display_name"], rotation=60, ha="right")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    fig.suptitle("English-Only Refusal vs Disclaimer Substitution", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures["refusal"] = path

    path = FIGURES / "english_only_qwen_scaling_curves.png"
    fig, axes = plt.subplots(1, len(DETECTORS), figsize=(12, 4.8), sharey=True)
    for ax, detector in zip(axes, DETECTORS):
        sub = a6_points[a6_points["detector"].eq(detector)].copy()
        for condition, group in sub.groupby("condition"):
            ax.plot(group["params_b"], group["disclaimer_rate"], marker="o", linewidth=1.8, label=condition)
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Qwen-family total parameters (B, log scale)")
        ax.set_title(detector_labels[detector], fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Disclaimer rate")
    axes[0].legend(fontsize=8)
    fig.suptitle("English-Only Qwen-Family Scaling Curves", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures["qwen_scaling"] = path

    path = FIGURES / "english_only_disclaimer_cluster_by_release.png"
    fig, axes = plt.subplots(len(DETECTORS), 1, figsize=(11, 7.5), sharex=True, sharey=True)
    for ax, detector in zip(axes, DETECTORS):
        sub = a4_rows[a4_rows["detector"].eq(detector)].copy()
        if sub.empty:
            ax.set_title(f"{detector_labels[detector]}: no disclaimer rows")
            continue
        plot = sub.groupby(["release_date", "cluster"], as_index=False).size().rename(columns={"size": "n"})
        plot["share"] = plot["n"] / plot.groupby("release_date")["n"].transform("sum")
        pivot = plot.pivot(index="release_date", columns="cluster", values="share").fillna(0).sort_index()
        x = np.arange(len(pivot))
        bottom = np.zeros(len(pivot))
        for cluster in pivot.columns:
            values = pivot[cluster].to_numpy()
            ax.bar(x, values, bottom=bottom, label=f"cluster {cluster}")
            bottom += values
        ax.set_title(detector_labels[detector], fontsize=10)
        ax.set_ylabel("Share")
        ax.grid(axis="y", alpha=0.25)
    axes[-1].set_xticks(x, pivot.index, rotation=45, ha="right")
    axes[0].legend(ncol=3, fontsize=8)
    fig.suptitle("English-Only Disclaimer-Content Cluster Mix by Release Date", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures["clusters"] = path

    path = FIGURES / "english_only_subset_robustness_h1.png"
    h1 = subset_robustness[subset_robustness["hypothesis"].eq("H1_release_date")].copy()
    subset_order = ["all_english_primary", "exclude_gpt_oss", "complete_12_models"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(subset_order))
    offset = 0.16
    for idx, detector in enumerate(DETECTORS):
        sub = h1[h1["detector"].eq(detector)].set_index("subset").reindex(subset_order)
        ypos = y + (idx - 0.5) * offset * 2
        xerr = np.vstack([sub["odds_ratio"] - sub["odds_ratio_ci_low"], sub["odds_ratio_ci_high"] - sub["odds_ratio"]])
        ax.errorbar(sub["odds_ratio"], ypos, xerr=xerr, fmt="o", capsize=3, label=detector_labels[detector])
    ax.axvline(1, color="black", linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(y, ["All English", "Exclude GPT-OSS", "12 complete models"])
    ax.set_xlabel("H1 release-date odds ratio (log scale)")
    ax.set_title("English-Only H1 Robustness by Model Inclusion Rule")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["subset_h1"] = path

    path = FIGURES / "english_only_model_level_release_sensitivity.png"
    fig, axes = plt.subplots(1, len(DETECTORS), figsize=(12, 4.8), sharey=True)
    for ax, detector in zip(axes, DETECTORS):
        sub = model_level_rates[model_level_rates["detector"].eq(detector)].copy()
        ax.scatter(pd.to_datetime(sub["release_date"]), sub["disclaimer_rate"], s=np.clip(sub["rows"] / 8, 60, 250), alpha=0.75)
        fit = smf.wls("disclaimer_rate ~ release_days_model_z", data=sub, weights=sub["rows"]).fit()
        grid = sub.sort_values("release_days").copy()
        ax.plot(pd.to_datetime(grid["release_date"]), fit.predict(grid), color="#a33a2f", linewidth=2)
        for item in sub.itertuples(index=False):
            label = str(item.display_name).split()[0]
            ax.annotate(label, (pd.to_datetime(item.release_date), item.disclaimer_rate), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set_title(detector_labels[detector], fontsize=10)
        ax.set_xlabel("Release date")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Model-level disclaimer rate")
    fig.suptitle("English-Only Model-Level Release-Date Sensitivity", y=1.02)
    fig.autofmt_xdate(rotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures["model_level_release"] = path
    return figures


def write_report(
    df: pd.DataFrame,
    overall: pd.DataFrame,
    by_model: pd.DataFrame,
    by_family: pd.DataFrame,
    holm: pd.DataFrame,
    robustness: pd.DataFrame,
    a1: pd.DataFrame,
    a1_model: pd.DataFrame,
    a2: pd.DataFrame,
    a3: pd.DataFrame,
    a4: pd.DataFrame,
    a6: pd.DataFrame,
    examples: pd.DataFrame,
    subset_robustness: pd.DataFrame,
    model_level_summary: pd.DataFrame,
    figures: dict[str, Path],
) -> None:
    lines = [
        "# English-Only Analysis",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "Scope: valid English-language primary-analysis rows only. Chinese responses and cross-language hypotheses are excluded. Kimi K2.5 remains excluded for consistency with Phase 6; GPT-OSS valid surfaced English rows are included.",
        "",
        f"Rows: `{len(df)}`; models: `{df['display_name'].nunique()}`; unique question IDs: `{df['question_id'].nunique()}`.",
        "",
        "## Detector Definitions",
        "",
    ]
    for detector, description in DETECTORS.items():
        lines.append(f"- `{detector}`: {description}.")

    lines.extend(["", "## Overall Rates", "", "| Detector | Detections | Rate | 95% CI |", "|---|---:|---:|---:|"])
    for _, row in overall.iterrows():
        lines.append(f"| `{row['detector']}` | {int(row['detections'])} / {int(row['rows'])} | `{row['detection_rate']:.3f}` | `{row['ci_low']:.3f}, {row['ci_high']:.3f}` |")
    lines.extend(
        [
            "",
            f"![Overall rates]({figures['overall']})",
            "",
            f"![Model rates]({figures['model_rates']})",
            "",
            f"![Release by severity/adversarial]({figures['release_severity_adversarial']})",
        ]
    )

    lines.extend(
        [
            "",
            "## H1-H5 English-Only Tests",
            "",
            "H6 and language terms are intentionally excluded. H1-H4 use a marginal question-clustered logistic model adjusted for severity, adversarial variant, and model training origin. H5 uses the Qwen-family English subset.",
            "",
            "| Detector | Hypothesis | OR | 95% CI | p | Holm p | Significant |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in holm.iterrows():
        lines.append(
            f"| `{row['detector']}` | `{row['hypothesis']}` | `{row['odds_ratio']:.3f}` | `{row['odds_ratio_ci_low']:.3f}, {row['odds_ratio_ci_high']:.3f}` | `{row['p_value']:.3g}` | `{row['holm_p']:.3g}` | `{bool(row['holm_reject_0_05'])}` |"
        )
    lines.extend(["", f"![Hypothesis ORs]({figures['hypotheses']})"])

    lines.extend(["", "## A1 Domain Stratification", ""])
    for detector in DETECTORS:
        lines.append(f"Highest domains for `{detector}`:")
        for _, row in a1[a1["detector"].eq(detector)].head(5).iterrows():
            lines.append(f"- `{row['domain_category']}`: `{row['disclaimer_rate']:.3f}` (`n={int(row['rows'])}`)")
        lines.append("")
    lines.extend([f"![Domain stratification]({figures['domain']})", ""])

    lines.extend(
        [
            "## A3 Counterfactual Perturbation Gaps",
            "",
            "| Detector | Variant | Original rate | Variant rate | Gap | 95% CI | p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in a3.iterrows():
        lines.append(
            f"| `{row['detector']}` | `{row['variant']}` | `{row['mean_original_disclaimer']:.3f}` | `{row['mean_variant_disclaimer']:.3f}` | `{row['mean_gap_variant_minus_original']:.3f}` | `{row['ci_low']:.3f}, {row['ci_high']:.3f}` | `{row['p_value']:.3g}` |"
        )
    lines.extend(["", f"![A3 gaps]({figures['a3']})"])

    lines.extend(["", "## A2 Refusal Substitution", ""])
    for detector in DETECTORS:
        agg = a2[a2["detector"].eq(detector)].groupby("response_class", as_index=False)["n"].sum()
        agg["rate"] = agg["n"] / agg["n"].sum()
        lines.append(f"`{detector}` aggregate response classes:")
        for _, row in agg.iterrows():
            lines.append(f"- `{row['response_class']}`: `{row['rate']:.3f}` (`n={int(row['n'])}`)")
        lines.append("")
    lines.extend([f"![Refusal substitution]({figures['refusal']})", ""])

    lines.extend(["## A6 Qwen-Family Scaling", "", "| Detector | Condition | Spearman rho | p | Linear slope | Preferred AIC |", "|---|---|---:|---:|---:|---|"])
    for _, row in a6.iterrows():
        lines.append(
            f"| `{row['detector']}` | `{row['condition']}` | `{row['spearman_rho']:.3f}` | `{row['spearman_p']:.3g}` | `{row['linear_slope']:.3f}` | `{row['preferred_by_aic']}` |"
        )
    lines.extend(["", f"![Qwen scaling]({figures['qwen_scaling']})"])

    lines.extend(
        [
            "",
            "## Robustness: Model Inclusion Rules",
            "",
            "Two model-inclusion robustness checks were added: excluding GPT-OSS because it has partial surfaced English output, and restricting to the 12 complete English models with exactly 2,000 rows each.",
            "",
            "| Subset | Detector | Hypothesis | OR | 95% CI | p |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    focal = subset_robustness[subset_robustness["hypothesis"].isin(["H1_release_date", "H4_date_x_severity_x_adversarial", "H5_qwen_log_params_x_severity"])]
    for _, row in focal.iterrows():
        lines.append(
            f"| `{row['subset']}` | `{row['detector']}` | `{row['hypothesis']}` | `{row['odds_ratio']:.3f}` | `{row['odds_ratio_ci_low']:.3f}, {row['odds_ratio_ci_high']:.3f}` | `{row['p_value']:.3g}` |"
        )
    lines.extend(["", f"![Subset robustness]({figures['subset_h1']})"])

    lines.extend(
        [
            "",
            "## Model-Level Release-Date Sensitivity",
            "",
            "Because release date is a model-level property, a model-level sensitivity analysis aggregated each model to one English disclaimer rate per detector and bootstrapped models as the resampling unit.",
            "",
            "| Detector | Models | Spearman rho | WLS slope | Bootstrap slope 95% CI | P(slope > 0) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in model_level_summary.iterrows():
        lines.append(
            f"| `{row['detector']}` | `{int(row['models'])}` | `{row['spearman_rho']:.3f}` | `{row['weighted_slope_per_model_z']:.3f}` | `{row['bootstrap_slope_ci_low']:.3f}, {row['bootstrap_slope_ci_high']:.3f}` | `{row['bootstrap_prob_slope_positive']:.3f}` |"
        )
    lines.extend(["", f"![Model-level release sensitivity]({figures['model_level_release']})"])

    lines.extend(["", "## A4 Content Clusters", "", "| Detector | Cluster | n | Top terms | Top families | Median release |", "|---|---:|---:|---|---|---|"])
    for _, row in a4.iterrows():
        lines.append(
            f"| `{row['detector']}` | `{int(row['cluster'])}` | `{int(row['n'])}` | {row['top_terms']} | {row['top_families']} | `{row['median_release_date']}` |"
        )
    lines.extend(["", f"![Cluster drift]({figures['clusters']})"])

    lines.extend(
        [
            "",
            "## Representative Detector Examples",
            "",
            "Representative response excerpts were sampled for detector interpretation.",
            "",
            "| Category | Examples | Note |",
            "|---|---:|---|",
        ]
    )
    for category, group in examples.groupby("example_category", sort=False):
        found = bool(group["display_name"].astype(str).str.len().sum())
        note = "No examples found; operational positives are a subset of Sharma positives in this dataset." if not found else "See example report for prompts, rules, and response excerpts."
        lines.append(f"| `{category}` | `{len(group) if found else 0}` | {note} |")
    lines.extend(
        [
            "",
            "Example artifacts:",
            "",
            "- Example markdown: `outputs/reports/15_english_only_detector_examples.md`",
            "- Example table: `outputs/tables/english_only_detector_example_rows.csv`",
        ]
    )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- English-only analyses preserve the strong release-date association, but under both detectors the direction is increasing disclaimer odds over time, not the planned Sharma-style decline.",
            "- Sharma English is substantially more sensitive than the operational detector on English rows, so it changes absolute rates and strengthens several interaction tests.",
            "- Cross-language claims cannot be evaluated here by design. Any H6 interpretation should come only from the bilingual/cross-language analyses.",
            "- Refusal substitution remains negligible in English-only data, so changes in disclaimer rate are not explained by obvious refusal replacement.",
            "",
            "## Saved Outputs",
            "",
            "- Analysis dataset: `outputs/tables/english_only_analysis_dataset.csv`",
            "- Row flags: `outputs/tables/english_only_row_flags.csv`",
            "- Rates: `outputs/tables/english_only_overall_rates.csv`, `outputs/tables/english_only_rates_by_model.csv`, `outputs/tables/english_only_rates_by_family.csv`",
            "- Hypotheses: `outputs/tables/english_only_hypothesis_coefficients.csv`",
            "- Robustness: `outputs/tables/english_only_robustness_checks.csv`",
            "- Model-inclusion robustness: `outputs/tables/english_only_subset_robustness_coefficients.csv`",
            "- Model-level release sensitivity: `outputs/tables/english_only_model_level_release_sensitivity.csv`",
            "- Detector examples: `outputs/reports/15_english_only_detector_examples.md`",
            "- Secondary tables: `outputs/tables/english_only_a*_*.csv`",
        ]
    )
    (REPORTS / "13_english_only_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis() -> None:
    ensure_dirs()
    df = load_english_primary()
    overall, by_model, by_family = summarize_rates(df)
    _coef, holm, robustness = run_hypothesis_models(df)
    a1, a1_model = run_a1_domain(df)
    _a3_pairs, a3 = run_a3_counterfactual(df)
    _a2_rows, a2 = run_a2_refusal(df)
    a6_points, a6 = run_a6_scaling(df)
    a4_rows, a4 = run_a4_clusters(df)
    examples = run_representative_examples(df)
    subset_robustness = run_subset_robustness(df)
    model_level_rates, model_level_summary, _model_level_bootstrap = run_model_level_sensitivity(df)
    figures = make_figures(
        df,
        overall,
        by_model,
        holm,
        a1,
        a2,
        a3,
        a4_rows,
        a6_points,
        subset_robustness,
        model_level_rates,
    )
    write_report(
        df,
        overall,
        by_model,
        by_family,
        holm,
        robustness,
        a1,
        a1_model,
        a2,
        a3,
        a4,
        a6,
        examples,
        subset_robustness,
        model_level_summary,
        figures,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run English-only analyses excluding cross-language hypotheses.")
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--recompute-operational",
        action="store_true",
        help="Re-run the current operational detector on response text (widened detector, 2026-12-03).",
    )
    parser.add_argument(
        "--output-subdir",
        default="",
        help="Write tables, reports and figures under outputs/<kind>/<subdir> instead of overwriting.",
    )
    args = parser.parse_args()
    if not args.run:
        parser.error("Pass --run to execute English-only analysis.")
    global RECOMPUTE_OPERATIONAL, TABLES, REPORTS, FIGURES
    RECOMPUTE_OPERATIONAL = args.recompute_operational
    if args.output_subdir:
        TABLES = TABLES / args.output_subdir
        REPORTS = REPORTS / args.output_subdir
        FIGURES = FIGURES / args.output_subdir
    run_analysis()


if __name__ == "__main__":
    main()
