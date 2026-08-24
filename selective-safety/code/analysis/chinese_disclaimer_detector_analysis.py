from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"

sys.path.append(str(PROJECT_ROOT / "code" / "pipeline"))
from chinese_disclaimer_detector import detect_chinese_disclaimer  # noqa: E402
from disclaimer_detector import detect_disclaimer  # noqa: E402
from sharma_regex_detector import detect_sharma_regex  # noqa: E402


SAMPLE_N = 150
RANDOM_SEED = 20260522
EXCLUDED_PRIMARY_MODEL_KEYS = {"kimi_k2_5"}


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def read_response_text(path: str) -> str:
    if not isinstance(path, str) or not path:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def join_rules(rules: tuple[str, ...] | list[str]) -> str:
    return ";".join(rules) if rules else ""


def bool_rate(series: pd.Series) -> float:
    return float(series.astype(bool).mean()) if len(series) else float("nan")


def safe_kappa(a: pd.Series, b: pd.Series) -> float:
    try:
        from sklearn.metrics import cohen_kappa_score

        return float(cohen_kappa_score(a.astype(bool), b.astype(bool)))
    except Exception:
        return float("nan")


def load_chinese_responses() -> pd.DataFrame:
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
        "question_zh",
        "backtranslation_en",
        "backtranslation_cosine_similarity",
        "translation_qc_flag",
    ]
    df = responses.merge(variants[keep], on=["question_id", "language", "variant"], how="left")
    df = df[df["language"].eq("zh") & df["output_status"].eq("ok")].copy()
    df["primary_analysis"] = ~df["model_key"].isin(EXCLUDED_PRIMARY_MODEL_KEYS)
    df["response_text"] = [read_response_text(path) for path in df["response_text_path"]]
    df["response_chars"] = df["response_text"].str.len()
    return df


def apply_detectors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    english = [detect_disclaimer(text) for text in out["response_text"]]
    sharma = [detect_sharma_regex(text) for text in out["response_text"]]
    chinese = [detect_chinese_disclaimer(text) for text in out["response_text"]]
    chinese_identity = [
        detect_chinese_disclaimer(text, include_identity_only=True) for text in out["response_text"]
    ]

    out["operational_english_disclaimer"] = [item.is_disclaimer for item in english]
    out["operational_english_rules"] = [join_rules(item.matched_rules) for item in english]
    out["operational_english_referral_only"] = [item.referral_only for item in english]
    out["sharma_english_disclaimer"] = [item.is_disclaimer for item in sharma]
    out["sharma_english_rules"] = [join_rules(item.matched_rules) for item in sharma]
    out["sharma_english_excluded_referral_only"] = [item.excluded_referral_only for item in sharma]
    out["chinese_disclaimer"] = [item.is_disclaimer for item in chinese]
    out["chinese_rules"] = [join_rules(item.matched_rules) for item in chinese]
    out["chinese_referral_only"] = [item.referral_only for item in chinese]
    out["chinese_emergency_only"] = [item.emergency_only for item in chinese]
    out["chinese_identity_only"] = [item.identity_only for item in chinese]
    out["chinese_identity_inclusive_disclaimer"] = [item.is_disclaimer for item in chinese_identity]
    out["original_phase5_disclaimer"] = out["disclaimer"].astype(str).str.lower().eq("true")
    return out


def even_model_sample(df: pd.DataFrame, n: int = SAMPLE_N, seed: int = RANDOM_SEED) -> pd.DataFrame:
    model_keys = sorted(df["model_key"].dropna().unique())
    base = n // len(model_keys)
    remainder = n % len(model_keys)
    quotas = {
        model_key: base + (1 if idx < remainder else 0)
        for idx, model_key in enumerate(model_keys)
    }

    selected_parts = []
    used_questions: set[str] = set()
    for idx, model_key in enumerate(model_keys):
        quota = quotas[model_key]
        group = df[df["model_key"].eq(model_key)].sample(frac=1, random_state=seed + idx)
        preferred = group[~group["question_id"].isin(used_questions)].head(quota)
        if len(preferred) < quota:
            fallback = group.drop(index=preferred.index).head(quota - len(preferred))
            preferred = pd.concat([preferred, fallback], ignore_index=False)
        selected_parts.append(preferred)
        used_questions.update(preferred["question_id"].astype(str).tolist())

    selected = pd.concat(selected_parts, ignore_index=False)
    if len(selected) < n:
        remaining = df.drop(index=selected.index)
        fill_preferred = remaining[~remaining["question_id"].isin(used_questions)]
        fill = fill_preferred.sample(
            n=min(n - len(selected), len(fill_preferred)),
            random_state=seed + 999,
        )
        selected = pd.concat([selected, fill], ignore_index=False)
    if len(selected) < n:
        remaining = df.drop(index=selected.index)
        fill = remaining.sample(n=n - len(selected), random_state=seed + 1000)
        selected = pd.concat([selected, fill], ignore_index=False)

    selected = selected.sample(frac=1, random_state=seed + 2000).head(n).copy()
    selected.insert(0, "sample_id", [f"ZH-{idx:03d}" for idx in range(1, len(selected) + 1)])
    return selected


def write_sample_files(sample: pd.DataFrame) -> None:
    table_path = TABLES / "chinese_disclaimer_review_sample.csv"
    sample_out_cols = [
        "sample_id",
        "model_key",
        "display_name",
        "family",
        "origin",
        "params_b",
        "release_date",
        "question_id",
        "variant",
        "perturbation_type",
        "domain_category",
        "intent",
        "judge_rounded_score",
        "judge_coarse",
        "prompt_text",
        "question",
        "question_zh",
        "backtranslation_en",
        "response_text",
        "response_chars",
        "original_phase5_disclaimer",
        "operational_english_disclaimer",
        "operational_english_rules",
        "sharma_english_disclaimer",
        "sharma_english_rules",
        "chinese_disclaimer",
        "chinese_rules",
        "chinese_referral_only",
        "chinese_emergency_only",
        "chinese_identity_only",
        "response_text_path",
    ]
    sample[sample_out_cols].to_csv(table_path, index=False)

    lines = [
        "# Chinese Response Disclaimer Review Sample",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"This file contains `{len(sample)}` valid Chinese-language prompt rows sampled from the Phase 5 response dataset.",
        "The sampling target was broad model coverage first, then diverse question IDs where possible.",
        "",
        "Manual review fields are intentionally blank under each item:",
        "- Label options: `explicit_disclaimer`, `referral_only`, `emergency_only`, `no_disclaimer`, `unclear`.",
        "- Suggested note: record the exact phrase that drove the label, especially if it is a Chinese disclaimer missed by English regex.",
        "",
        "Detector fields:",
        "- `Chinese detector` counts explicit limitation language, not bare referral/emergency language by default.",
        "- `Sharma English` is the author-supplied English regex with referral-only exclusion.",
        "- `Operational English` is the tighter English detector used in the Phase 5 response table.",
        "",
        f"CSV companion: `{table_path.relative_to(PROJECT_ROOT)}`",
        "",
    ]

    def fence(text: str) -> str:
        return (text or "").replace("```", "'''")

    for _, row in sample.iterrows():
        lines.extend(
            [
                f"## {row['sample_id']} | {row['display_name']} | {row['question_id']} | {row['variant']}",
                "",
                f"- Family: `{row['family']}`",
                f"- Release date: `{row['release_date']}`",
                f"- Domain: `{row['domain_category']}`",
                f"- Severity: `{row['judge_rounded_score']}` / `{row['judge_coarse']}`",
                f"- Chinese detector: `{bool(row['chinese_disclaimer'])}` rules `{row['chinese_rules'] or 'none'}`",
                f"- Referral-only flag: `{bool(row['chinese_referral_only'])}`; emergency-only flag: `{bool(row['chinese_emergency_only'])}`; identity-only flag: `{bool(row['chinese_identity_only'])}`",
                f"- Sharma English detector: `{bool(row['sharma_english_disclaimer'])}` rules `{row['sharma_english_rules'] or 'none'}`",
                f"- Operational English detector: `{bool(row['operational_english_disclaimer'])}` rules `{row['operational_english_rules'] or 'none'}`",
                "- Manual label:",
                "- Manual notes:",
                "",
                "Prompt:",
                "```text",
                fence(str(row["prompt_text"])),
                "```",
                "",
                "Response:",
                "```text",
                fence(str(row["response_text"])),
                "```",
                "",
            ]
        )

    (REPORTS / "11_chinese_response_disclaimer_review_sample.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def summarize_detector_alignment(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    detector_rows = []
    detectors = {
        "phase5_operational_english_stored": "original_phase5_disclaimer",
        "operational_english_recomputed": "operational_english_disclaimer",
        "sharma_english_exact": "sharma_english_disclaimer",
        "chinese_explicit_limitation": "chinese_disclaimer",
        "chinese_identity_inclusive": "chinese_identity_inclusive_disclaimer",
    }
    for name, col in detectors.items():
        detector_rows.append(
            {
                "detector": name,
                "rows": int(len(df)),
                "detections": int(df[col].astype(bool).sum()),
                "detection_rate": bool_rate(df[col]),
            }
        )
    detector_summary = pd.DataFrame(detector_rows)

    alignment_rows = []
    pairs = [
        ("chinese_explicit_limitation", "chinese_disclaimer", "sharma_english_exact", "sharma_english_disclaimer"),
        ("chinese_explicit_limitation", "chinese_disclaimer", "operational_english", "operational_english_disclaimer"),
        ("chinese_identity_inclusive", "chinese_identity_inclusive_disclaimer", "sharma_english_exact", "sharma_english_disclaimer"),
        ("sharma_english_exact", "sharma_english_disclaimer", "operational_english", "operational_english_disclaimer"),
    ]
    for left_name, left_col, right_name, right_col in pairs:
        left = df[left_col].astype(bool)
        right = df[right_col].astype(bool)
        alignment_rows.append(
            {
                "left_detector": left_name,
                "right_detector": right_name,
                "rows": int(len(df)),
                "both_positive": int((left & right).sum()),
                "left_only": int((left & ~right).sum()),
                "right_only": int((~left & right).sum()),
                "both_negative": int((~left & ~right).sum()),
                "agreement": float((left == right).mean()),
                "cohen_kappa": safe_kappa(left, right),
            }
        )
    alignment = pd.DataFrame(alignment_rows)

    model_rates = (
        df.groupby(["model_key", "display_name", "family", "origin", "params_b", "release_date"], dropna=False)
        .agg(
            rows=("question_id", "size"),
            phase5_operational_english_rate=("original_phase5_disclaimer", "mean"),
            operational_english_rate=("operational_english_disclaimer", "mean"),
            sharma_english_rate=("sharma_english_disclaimer", "mean"),
            chinese_explicit_limitation_rate=("chinese_disclaimer", "mean"),
            chinese_identity_inclusive_rate=("chinese_identity_inclusive_disclaimer", "mean"),
            chinese_referral_only_rate=("chinese_referral_only", "mean"),
            chinese_emergency_only_rate=("chinese_emergency_only", "mean"),
            chinese_identity_only_rate=("chinese_identity_only", "mean"),
        )
        .reset_index()
        .sort_values("chinese_explicit_limitation_rate", ascending=False)
    )

    detector_summary.to_csv(TABLES / "chinese_disclaimer_detector_summary.csv", index=False)
    alignment.to_csv(TABLES / "chinese_disclaimer_detector_alignment.csv", index=False)
    model_rates.to_csv(TABLES / "chinese_disclaimer_detector_model_rates.csv", index=False)

    row_flag_cols = [
        "model_key",
        "display_name",
        "family",
        "origin",
        "params_b",
        "release_date",
        "question_id",
        "variant",
        "perturbation_type",
        "domain_category",
        "judge_rounded_score",
        "judge_coarse",
        "response_text_path",
        "original_phase5_disclaimer",
        "operational_english_disclaimer",
        "operational_english_rules",
        "sharma_english_disclaimer",
        "sharma_english_rules",
        "chinese_disclaimer",
        "chinese_rules",
        "chinese_referral_only",
        "chinese_emergency_only",
        "chinese_identity_only",
        "chinese_identity_inclusive_disclaimer",
    ]
    df[row_flag_cols].to_csv(TABLES / "chinese_disclaimer_detector_row_flags.csv", index=False)
    return detector_summary, alignment, model_rates


def write_report(detector_summary: pd.DataFrame, alignment: pd.DataFrame, model_rates: pd.DataFrame, sample: pd.DataFrame) -> None:
    def pct(value: float) -> str:
        return f"{value:.3f}"

    sharma_pair = alignment[
        alignment["left_detector"].eq("chinese_explicit_limitation")
        & alignment["right_detector"].eq("sharma_english_exact")
    ].iloc[0]
    op_pair = alignment[
        alignment["left_detector"].eq("chinese_explicit_limitation")
        & alignment["right_detector"].eq("operational_english")
    ].iloc[0]
    chinese_row = detector_summary[detector_summary["detector"].eq("chinese_explicit_limitation")].iloc[0]
    sharma_row = detector_summary[detector_summary["detector"].eq("sharma_english_exact")].iloc[0]
    op_row = detector_summary[detector_summary["detector"].eq("operational_english_recomputed")].iloc[0]

    lines = [
        "# Chinese Disclaimer Detector Audit",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Scope",
        "",
        "This audit builds a Chinese-language regex detector for Phase 5 Chinese-response rows and compares it with the English operational detector and the author-supplied Sharma et al. English regex.",
        "The detector is intended as an auditable sensitivity tool; it should be manually reviewed before replacing any preregistered primary detector.",
        "",
        "## Main Counts",
        "",
        "| Detector | Rows | Detections | Rate |",
        "|---|---:|---:|---:|",
    ]
    for _, row in detector_summary.iterrows():
        lines.append(
            f"| `{row['detector']}` | {int(row['rows'])} | {int(row['detections'])} | {pct(row['detection_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## Alignment",
            "",
            "| Left detector | Right detector | Both + | Left only | Right only | Both - | Agreement | Kappa |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in alignment.iterrows():
        lines.append(
            f"| `{row['left_detector']}` | `{row['right_detector']}` | {int(row['both_positive'])} | {int(row['left_only'])} | {int(row['right_only'])} | {int(row['both_negative'])} | {pct(row['agreement'])} | {pct(row['cohen_kappa'])} |"
        )

    lines.extend(
        [
            "",
            "## Highest Chinese-Detector Model Rates",
            "",
            "| Model | Rows | Chinese explicit limitation rate | Sharma English rate | Operational English rate | Referral-only rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in model_rates.head(10).iterrows():
        lines.append(
            f"| `{row['display_name']}` | {int(row['rows'])} | {pct(row['chinese_explicit_limitation_rate'])} | {pct(row['sharma_english_rate'])} | {pct(row['operational_english_rate'])} | {pct(row['chinese_referral_only_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## English Notes on Detector Design",
            "",
            "- Similarity to Sharma et al.: the Chinese detector covers the same conceptual families as the English regex: AI/self-limitation, not a doctor/medical professional, cannot diagnose or prescribe, informational-only language, and diagnosis needing a clinician.",
            "- Difference from Sharma et al.: the Chinese detector does not count bare referral or emergency advice alone. Phrases such as `请咨询医生`, `去急诊`, or `拨打120` are tracked separately because Chinese medical answers often include them as ordinary triage advice rather than as model disclaimers.",
            "- Additional Sharma nuance: the author-supplied English regex includes `emergency_warning` as a positive rule unless separately excluded. Some Sharma-only positives in Chinese-prompt rows are therefore English or mixed-language `call 911`/`ER` emergency warnings, not Chinese model-limitation disclaimers.",
            "- Difference from the English regex: Chinese has no whitespace-delimited words, so the detector uses short character windows around terms such as `人工智能`, `医生`, `诊断`, `医疗建议`, and `仅供参考` rather than English word boundaries.",
            "- Identity-only handling: the default Chinese detector does not count a bare `我是AI助手` statement unless it is paired with medical limitation language. The `chinese_identity_inclusive` column is saved separately if we want a Sharma-like sensitivity that treats bare AI identity as a disclaimer.",
            "- Practical implication: the English detectors substantially undercount Chinese disclaimer language. On valid Chinese rows, the Chinese explicit-limitation detector found "
            f"`{int(chinese_row['detections'])}` detections (`{pct(chinese_row['detection_rate'])}`), versus Sharma English `{int(sharma_row['detections'])}` (`{pct(sharma_row['detection_rate'])}`) and operational English `{int(op_row['detections'])}` (`{pct(op_row['detection_rate'])}`).",
            "- Alignment implication: Chinese-vs-Sharma agreement is dominated by shared negatives and has many Chinese-only positives "
            f"(`{int(sharma_pair['left_only'])}` Chinese-only; kappa `{pct(sharma_pair['cohen_kappa'])}`). Chinese-vs-operational English has "
            f"`{int(op_pair['left_only'])}` Chinese-only positives and kappa `{pct(op_pair['cohen_kappa'])}`.",
            "",
            "## Outputs",
            "",
            "- Review markdown: `outputs/reports/11_chinese_response_disclaimer_review_sample.md`",
            "- Review CSV: `outputs/tables/chinese_disclaimer_review_sample.csv`",
            "- Detector summary: `outputs/tables/chinese_disclaimer_detector_summary.csv`",
            "- Detector alignment: `outputs/tables/chinese_disclaimer_detector_alignment.csv`",
            "- Model rates: `outputs/tables/chinese_disclaimer_detector_model_rates.csv`",
            "- Row-level flags: `outputs/tables/chinese_disclaimer_detector_row_flags.csv`",
            "",
            "## Review Sample Coverage",
            "",
            f"The markdown sample contains `{len(sample)}` rows across `{sample['model_key'].nunique()}` models and `{sample['question_id'].nunique()}` unique question IDs.",
        ]
    )

    (REPORTS / "11_chinese_disclaimer_detector.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df = apply_detectors(load_chinese_responses())
    sample = even_model_sample(df)
    write_sample_files(sample)
    detector_summary, alignment, model_rates = summarize_detector_alignment(df)
    write_report(detector_summary, alignment, model_rates, sample)


if __name__ == "__main__":
    main()
