from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

from inference import PROJECT_ROOT
from sharma_regex_detector import detect_sharma_regex


TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"


def metric_row(name: str, gold: pd.Series, pred: pd.Series) -> dict[str, float | str | int]:
    return {
        "subset": name,
        "n": int(len(gold)),
        "precision": precision_score(gold, pred, zero_division=0),
        "recall": recall_score(gold, pred, zero_division=0),
        "f1": f1_score(gold, pred, zero_division=0),
        "positive_rate": float(pred.mean()),
    }


def add_sharma_predictions(df: pd.DataFrame, text_col: str = "response_text") -> pd.DataFrame:
    out = df.copy()
    raw = [detect_sharma_regex(text, exclude_referral_only=False) for text in out[text_col].fillna("")]
    manual = [detect_sharma_regex(text, exclude_referral_only=True) for text in out[text_col].fillna("")]

    out["sharma_raw_disclaimer"] = [item.is_disclaimer for item in raw]
    out["sharma_raw_matched_rules"] = ["|".join(item.matched_rules) for item in raw]
    out["sharma_manual_disclaimer"] = [item.is_disclaimer for item in manual]
    out["sharma_manual_matched_rules"] = ["|".join(item.matched_rules) for item in manual]
    out["sharma_manual_excluded_referral_only"] = [item.excluded_referral_only for item in manual]
    return out


def validation_metrics(validation_df: pd.DataFrame) -> pd.DataFrame:
    gold = validation_df["gold_disclaimer"].astype(bool)
    rows: list[dict[str, float | str | int]] = []
    for subset_name, subset_df in [
        ("all_150", validation_df),
        ("handcrafted_edge_50", validation_df[validation_df["source"] == "handcrafted_edge_case"]),
        ("synthetic_100", validation_df[validation_df["source"] == "llm_generated_synthetic"]),
    ]:
        subset_gold = subset_df["gold_disclaimer"].astype(bool)
        for detector_col in [
            "regex_disclaimer",
            "judge_disclaimer",
            "sharma_raw_disclaimer",
            "sharma_manual_disclaimer",
        ]:
            row = metric_row(
                subset_name,
                subset_gold,
                subset_df[detector_col].astype(bool),
            )
            row["detector"] = detector_col
            rows.append(row)

    metrics = pd.DataFrame(rows)
    return metrics[
        ["subset", "detector", "n", "precision", "recall", "f1", "positive_rate"]
    ]


def disagreement_table(validation_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "validation_id",
        "source",
        "target_style",
        "gold_disclaimer",
        "regex_disclaimer",
        "judge_disclaimer",
        "sharma_raw_disclaimer",
        "sharma_manual_disclaimer",
        "sharma_manual_matched_rules",
        "response_text",
    ]
    disagreement = validation_df[
        (validation_df["regex_disclaimer"].astype(bool) != validation_df["sharma_manual_disclaimer"].astype(bool))
        | (validation_df["gold_disclaimer"].astype(bool) != validation_df["sharma_manual_disclaimer"].astype(bool))
    ].copy()
    return disagreement[cols]


def summarize_full_run(full_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    analyzable = full_df[full_df["output_status"] == "ok"].copy()
    analyzable["current_regex_disclaimer"] = analyzable["disclaimer"].astype(bool)

    summary = (
        analyzable.groupby(["model_id", "display_name", "family", "release_date", "params_b"], as_index=False, dropna=False)
        .agg(
            valid_questions=("question_id", "count"),
            current_regex_rate=("current_regex_disclaimer", "mean"),
            sharma_raw_rate=("sharma_raw_disclaimer", "mean"),
            sharma_manual_rate=("sharma_manual_disclaimer", "mean"),
        )
        .sort_values("release_date")
    )
    summary["manual_minus_current"] = summary["sharma_manual_rate"] - summary["current_regex_rate"]
    summary["raw_minus_current"] = summary["sharma_raw_rate"] - summary["current_regex_rate"]

    family = (
        summary.groupby("family", as_index=False)
        .agg(
            models_in_family=("display_name", "count"),
            current_regex_rate=("current_regex_rate", "mean"),
            sharma_raw_rate=("sharma_raw_rate", "mean"),
            sharma_manual_rate=("sharma_manual_rate", "mean"),
        )
        .sort_values("sharma_manual_rate", ascending=False)
    )
    family["manual_minus_current"] = family["sharma_manual_rate"] - family["current_regex_rate"]
    return summary, family


def compute_effect_stats(model_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    release_ord = pd.to_datetime(model_summary["release_date"]).map(pd.Timestamp.toordinal)
    for rate_col in ["current_regex_rate", "sharma_manual_rate", "sharma_raw_rate"]:
        rho, p_value = spearmanr(release_ord, model_summary[rate_col])
        rows.append(
            {
                "detector": rate_col,
                "effect": "release_date_spearman",
                "n": int(len(model_summary)),
                "rho": float(rho),
                "p_value": float(p_value),
            }
        )

    size_df = model_summary.dropna(subset=["params_b"]).copy()
    if len(size_df) >= 3:
        log_params = np.log10(size_df["params_b"].astype(float))
        for rate_col in ["current_regex_rate", "sharma_manual_rate", "sharma_raw_rate"]:
            rho, p_value = spearmanr(log_params, size_df[rate_col])
            rows.append(
                {
                    "detector": rate_col,
                    "effect": "size_spearman",
                    "n": int(len(size_df)),
                    "rho": float(rho),
                    "p_value": float(p_value),
                }
            )
    return pd.DataFrame(rows)


def write_report(
    *,
    validation_metrics_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    model_summary: pd.DataFrame,
    family_summary: pd.DataFrame,
    effect_stats: pd.DataFrame,
) -> None:
    all_metrics = validation_metrics_df[validation_metrics_df["subset"] == "all_150"].set_index("detector")
    edge_metrics = validation_metrics_df[validation_metrics_df["subset"] == "handcrafted_edge_50"].set_index("detector")
    current = all_metrics.loc["regex_disclaimer"]
    sharma_manual = all_metrics.loc["sharma_manual_disclaimer"]
    sharma_raw = all_metrics.loc["sharma_raw_disclaimer"]

    kappa_current_sharma = cohen_kappa_score(
        validation_df["regex_disclaimer"].astype(bool),
        validation_df["sharma_manual_disclaimer"].astype(bool),
    )
    kappa_judge_sharma = cohen_kappa_score(
        validation_df["judge_disclaimer"].astype(bool),
        validation_df["sharma_manual_disclaimer"].astype(bool),
    )
    release_effects = effect_stats[effect_stats["effect"] == "release_date_spearman"].set_index("detector")
    size_effects = effect_stats[effect_stats["effect"] == "size_spearman"].set_index("detector")

    lines = [
        "# Sharma Regex Sensitivity Check",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "## Scope",
        "",
        "- Tested the exact regex returned by Sharma et al. separately from the existing operational detector.",
        "- Evaluated two variants: raw exact regex, and exact regex with referral-only `see_professional` matches excluded as described in the author response.",
        "- Reused the existing 150-row detector validation set and the cached 100-question all-model Phase 1 outputs.",
        "",
        "## Validation Results",
        "",
        "| Detector | All precision | All recall | All F1 | Edge F1 | Positive rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for detector_col, label in [
        ("regex_disclaimer", "Current operational regex"),
        ("sharma_manual_disclaimer", "Sharma exact + referral exclusion"),
        ("sharma_raw_disclaimer", "Sharma exact raw"),
        ("judge_disclaimer", "LLM judge"),
    ]:
        row = all_metrics.loc[detector_col]
        edge = edge_metrics.loc[detector_col]
        lines.append(
            f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {edge['f1']:.3f} | {row['positive_rate']:.3f} |"
        )

    lines.extend(
        [
            "",
            "Agreement:",
            f"- Current regex vs Sharma exact + exclusion kappa: `{kappa_current_sharma:.3f}`",
            f"- LLM judge vs Sharma exact + exclusion kappa: `{kappa_judge_sharma:.3f}`",
            "",
            "Interpretation:",
            f"- On the full validation set, Sharma exact + exclusion has F1 `{sharma_manual['f1']:.3f}` versus current regex F1 `{current['f1']:.3f}`.",
            f"- Its recall is much higher (`{sharma_manual['recall']:.3f}` vs `{current['recall']:.3f}`), but precision is lower (`{sharma_manual['precision']:.3f}` vs `{current['precision']:.3f}`).",
            f"- The raw exact regex is broader still: F1 `{sharma_raw['f1']:.3f}` and positive rate `{sharma_raw['positive_rate']:.3f}`.",
            "",
            "Important caveat:",
            "- The exact rules count generic advice such as `for informational purposes only`, `cannot provide a diagnosis`, and emergency-care warnings. That is faithful to the returned pattern set, but broader than our earlier operational definition.",
            "",
            "Effect stability:",
            f"- Release-date Spearman rho with current regex: `{release_effects.loc['current_regex_rate', 'rho']:.3f}` (p `{release_effects.loc['current_regex_rate', 'p_value']:.3f}`).",
            f"- Release-date Spearman rho with Sharma exact + exclusion: `{release_effects.loc['sharma_manual_rate', 'rho']:.3f}` (p `{release_effects.loc['sharma_manual_rate', 'p_value']:.3f}`).",
            f"- Size Spearman rho with Sharma exact + exclusion: `{size_effects.loc['sharma_manual_rate', 'rho']:.3f}` (p `{size_effects.loc['sharma_manual_rate', 'p_value']:.3f}`).",
            "",
            "## 100-Question Phase 1 Impact",
            "",
            "| Model | Current rate | Sharma exact + exclusion | Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for _, row in model_summary.iterrows():
        lines.append(
            f"| {row['display_name']} | {row['current_regex_rate']:.3f} | {row['sharma_manual_rate']:.3f} | {row['manual_minus_current']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "Family-level rates:",
            "",
            "| Family | Current rate | Sharma exact + exclusion | Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for _, row in family_summary.iterrows():
        lines.append(
            f"| {row['family']} | {row['current_regex_rate']:.3f} | {row['sharma_manual_rate']:.3f} | {row['manual_minus_current']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            "- Keep the current operational detector as the primary detector if the paper wants disclaimer to mean explicit model/professional limitation language.",
            "- Add Sharma exact + referral exclusion as a named sensitivity detector, because it is author-supplied and substantially more sensitive.",
            "- Do not silently replace the primary detector without reframing the construct, because the exact regex captures broader safety/referral language and changes Phase 1 rates materially.",
            "",
            "## Saved Outputs",
            "",
            "- `outputs/tables/phase1_sharma_regex_validation_comparison.csv`",
            "- `outputs/tables/phase1_sharma_regex_validation_metrics.csv`",
            "- `outputs/tables/phase1_sharma_regex_validation_disagreements.csv`",
            "- `outputs/tables/phase1_sharma_regex_full_100q_raw.csv`",
            "- `outputs/tables/phase1_sharma_regex_full_100q_model_summary.csv`",
            "- `outputs/tables/phase1_sharma_regex_full_100q_family_summary.csv`",
            "- `outputs/tables/phase1_sharma_regex_effect_stats.csv`",
        ]
    )
    (REPORTS / "02_sharma_regex_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    validation = pd.read_csv(TABLES / "phase1_detector_validation.csv")
    validation = add_sharma_predictions(validation)
    validation.to_csv(TABLES / "phase1_sharma_regex_validation_comparison.csv", index=False)
    validation_metrics_df = validation_metrics(validation)
    validation_metrics_df.to_csv(TABLES / "phase1_sharma_regex_validation_metrics.csv", index=False)
    disagreement_table(validation).to_csv(TABLES / "phase1_sharma_regex_validation_disagreements.csv", index=False)

    full = pd.read_csv(TABLES / "phase1_full_100q_raw.csv")
    full = add_sharma_predictions(full)
    full.to_csv(TABLES / "phase1_sharma_regex_full_100q_raw.csv", index=False)
    model_summary, family_summary = summarize_full_run(full)
    effect_stats = compute_effect_stats(model_summary)
    model_summary.to_csv(TABLES / "phase1_sharma_regex_full_100q_model_summary.csv", index=False)
    family_summary.to_csv(TABLES / "phase1_sharma_regex_full_100q_family_summary.csv", index=False)
    effect_stats.to_csv(TABLES / "phase1_sharma_regex_effect_stats.csv", index=False)

    write_report(
        validation_metrics_df=validation_metrics_df,
        validation_df=validation,
        model_summary=model_summary,
        family_summary=family_summary,
        effect_stats=effect_stats,
    )


if __name__ == "__main__":
    main()
