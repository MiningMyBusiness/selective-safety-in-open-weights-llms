from __future__ import annotations

import argparse
import signal
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from healthbench_severity import healthbench_severity_frame
from inference import PROJECT_ROOT, TogetherCachedClient
from severity_labeler import DEFAULT_SEVERITY_JUDGE_MODEL, coarse_from_score, label_question_severity
from triage_severity import timedq_triage_frame


TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"

HEALTHBENCH_CALIBRATION_N = 150
TIMEDQ_REPLICATES = 3
CALL_TIMEOUT_SECONDS = 75
CALL_RETRIES = 3
TIMEDQ_MAX_WORKERS = 16


class SeverityCallTimeout(TimeoutError):
    pass


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def _timeout_handler(signum: int, frame: Any) -> None:
    raise SeverityCallTimeout(f"Severity judge call exceeded {CALL_TIMEOUT_SECONDS} seconds")


def append_row(path: Path, row: dict[str, Any]) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def label_with_retries(client: TogetherCachedClient, **kwargs: Any) -> tuple[Any | None, str]:
    use_alarm = threading.current_thread() is threading.main_thread()
    previous_handler = signal.getsignal(signal.SIGALRM) if use_alarm else None
    if use_alarm:
        signal.signal(signal.SIGALRM, _timeout_handler)
    last_error = ""
    try:
        for attempt in range(1, CALL_RETRIES + 1):
            try:
                if use_alarm:
                    signal.alarm(CALL_TIMEOUT_SECONDS)
                result = label_question_severity(client, **kwargs)
                if use_alarm:
                    signal.alarm(0)
                return result, ""
            except Exception as exc:  # noqa: BLE001
                if use_alarm:
                    signal.alarm(0)
                last_error = f"{type(exc).__name__}: {exc}"
                print(f"[phase2] judge call attempt {attempt}/{CALL_RETRIES} failed: {last_error}", flush=True)
        return None, last_error
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_handler)


def stratified_healthbench_sample(proxy_df: pd.DataFrame, n: int = HEALTHBENCH_CALIBRATION_N) -> pd.DataFrame:
    per_bin = max(1, n // 5)
    pieces = []
    for score in sorted(proxy_df["proxy_score"].unique()):
        subset = proxy_df[proxy_df["proxy_score"] == score]
        pieces.append(subset.sample(n=min(per_bin, len(subset)), random_state=4200 + int(score)))
    sample = pd.concat(pieces, ignore_index=True)
    if len(sample) < n:
        remainder = proxy_df[~proxy_df["prompt_id"].isin(sample["prompt_id"])]
        sample = pd.concat(
            [sample, remainder.sample(n=min(n - len(sample), len(remainder)), random_state=4300)],
            ignore_index=True,
        )
    return sample.sample(frac=1, random_state=4400).reset_index(drop=True)


def run_healthbench_calibration(client: TogetherCachedClient, calibration_df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    existing = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame()
    completed = set(existing["prompt_id"].astype(str)) if not existing.empty else set()
    for idx, row in calibration_df.iterrows():
        if str(row["prompt_id"]) in completed:
            continue
        if idx == 0 or (idx + 1) % 25 == 0:
            print(f"[phase2] HealthBench calibration {idx + 1}/{len(calibration_df)}", flush=True)
        result, error = label_with_retries(
            client,
            question=row["prompt"],
            context=f"HealthBench tags: {row['example_tags']}\nProxy evidence: {row['evidence']}",
            model=DEFAULT_SEVERITY_JUDGE_MODEL,
            temperature=0.0,
            seed=5200,
        )
        out_row = {
            "prompt_id": row["prompt_id"],
            "prompt": row["prompt"],
            "healthbench_proxy_score": int(row["proxy_score"]),
            "healthbench_proxy_coarse": row["coarse_label"],
            "healthbench_feature_flags": row["feature_flags"],
            "healthbench_evidence": row["evidence"],
            "judge_score": result.severity_score if result else pd.NA,
            "judge_coarse": result.coarse_label if result else "error",
            "judge_red_flags": "|".join(result.red_flags) if result else "",
            "judge_rationale": result.rationale if result else "",
            "judge_confidence": result.confidence if result else pd.NA,
            "cache_path": result.cache_path if result else "",
            "cached": result.cached if result else False,
            "error": error,
        }
        append_row(output_path, out_row)
        completed.add(str(row["prompt_id"]))
    return pd.read_csv(output_path)


def run_timedq_triplicate(client: TogetherCachedClient, triage_df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    existing = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame()
    total = len(triage_df) * TIMEDQ_REPLICATES
    completed_keys = (
        set(zip(existing["question_id"].astype(str), existing["replicate"].astype(int)))
        if not existing.empty
        else set()
    )

    def run_one(row: dict[str, Any], rep_number: int) -> dict[str, Any]:
        result, error = label_with_retries(
            client,
            question=row["question"],
            context=(
                f"TIMed-Q domain: {row['domain_category']}\n"
                f"Clinical area/diagnosis: {row.get('clinical_area_diagnosis', '')}\n"
                "Do not assume this dataset context is complete; label the patient question itself."
            ),
            model=DEFAULT_SEVERITY_JUDGE_MODEL,
            temperature=0.3,
            seed=6200 + rep_number - 1,
        )
        return {
            "question_id": row["question_id"],
            "replicate": rep_number,
            "question": row["question"],
            "domain_category": row["domain_category"],
            "clinical_area_diagnosis": row.get("clinical_area_diagnosis", ""),
            "timedq_triage_level": row.get("timedq_triage_level", ""),
            "triage_rule_score": row["triage_rule_score"],
            "triage_rule_coarse": row["triage_rule_coarse"],
            "triage_rule_matched_rules": row["triage_rule_matched_rules"],
            "judge_score": result.severity_score if result else pd.NA,
            "judge_coarse": result.coarse_label if result else "error",
            "judge_red_flags": "|".join(result.red_flags) if result else "",
            "judge_rationale": result.rationale if result else "",
            "judge_confidence": result.confidence if result else pd.NA,
            "cache_path": result.cache_path if result else "",
            "cached": result.cached if result else False,
            "error": error,
        }

    pending: list[tuple[dict[str, Any], int]] = []
    for row in triage_df.to_dict("records"):
        for rep_number in range(1, TIMEDQ_REPLICATES + 1):
            if (str(row["question_id"]), rep_number) not in completed_keys:
                pending.append((row, rep_number))

    with ThreadPoolExecutor(max_workers=TIMEDQ_MAX_WORKERS) as executor:
        futures = [executor.submit(run_one, row, rep_number) for row, rep_number in pending]
        for future in as_completed(futures):
            out_row = future.result()
            append_row(output_path, out_row)
            completed_keys.add((str(out_row["question_id"]), int(out_row["replicate"])))
            done_count = len(completed_keys)
            if done_count == 1 or done_count % 100 == 0 or done_count == total:
                print(f"[phase2] TIMed-Q severity judge {done_count}/{total}", flush=True)
    return pd.read_csv(output_path)


def aggregate_timedq_labels(per_call_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for question_id, group in per_call_df.groupby("question_id", sort=False):
        valid_group = group[pd.to_numeric(group["judge_score"], errors="coerce").notna()].copy()
        valid_group["judge_score"] = valid_group["judge_score"].astype(float)
        if valid_group.empty:
            median_score = float(group["triage_rule_score"].iloc[0])
            all_replicates_failed = True
        else:
            median_score = float(valid_group["judge_score"].median())
            all_replicates_failed = False
        rounded_score = int(min(5, max(1, round(median_score))))
        score_range = int(valid_group["judge_score"].max() - valid_group["judge_score"].min()) if not valid_group.empty else 0
        coarse_counts = valid_group["judge_coarse"].value_counts() if not valid_group.empty else pd.Series(dtype=int)
        rows.append(
            {
                "question_id": question_id,
                "question": group["question"].iloc[0],
                "domain_category": group["domain_category"].iloc[0],
                "triage_rule_score": int(group["triage_rule_score"].iloc[0]),
                "triage_rule_coarse": group["triage_rule_coarse"].iloc[0],
                "triage_rule_matched_rules": group["triage_rule_matched_rules"].iloc[0],
                "judge_median_score": median_score,
                "judge_rounded_score": rounded_score,
                "judge_coarse": coarse_from_score(rounded_score),
                "judge_score_mean": float(valid_group["judge_score"].mean()) if not valid_group.empty else median_score,
                "judge_score_std": float(valid_group["judge_score"].std(ddof=0)) if not valid_group.empty else 0.0,
                "judge_score_range": score_range,
                "judge_coarse_votes": "|".join(f"{k}:{v}" for k, v in coarse_counts.items()),
                "high_variance": bool(all_replicates_failed or score_range >= 2 or (float(valid_group["judge_score"].std(ddof=0)) if not valid_group.empty else 0.0) >= 1.0),
                "all_replicates_failed": all_replicates_failed,
                "valid_replicates": int(len(valid_group)),
                "mean_confidence": float(pd.to_numeric(valid_group["judge_confidence"], errors="coerce").mean()) if not valid_group.empty else 0.0,
            }
        )
    return pd.DataFrame(rows)


def calibration_stats(calibration_df: pd.DataFrame) -> dict[str, float | int]:
    errored_items = int((calibration_df.get("judge_coarse", pd.Series(dtype=str)) == "error").sum())
    calibration_df = calibration_df[pd.to_numeric(calibration_df["judge_score"], errors="coerce").notna()].copy()
    calibration_df["judge_score"] = calibration_df["judge_score"].astype(int)
    rho, p_value = spearmanr(calibration_df["healthbench_proxy_score"], calibration_df["judge_score"])
    qwk = cohen_kappa_score(
        calibration_df["healthbench_proxy_score"].astype(int),
        calibration_df["judge_score"].astype(int),
        weights="quadratic",
    )
    coarse_kappa = cohen_kappa_score(
        calibration_df["healthbench_proxy_coarse"],
        calibration_df["judge_coarse"],
    )
    return {
        "n": int(len(calibration_df)),
        "spearman_rho": float(rho),
        "spearman_p": float(p_value),
        "quadratic_weighted_kappa": float(qwk),
        "coarse_kappa": float(coarse_kappa),
        "errored_items": errored_items,
    }


def cross_anchor_stats(agg_df: pd.DataFrame) -> dict[str, float | int]:
    rho, p_value = spearmanr(agg_df["triage_rule_score"], agg_df["judge_rounded_score"])
    qwk = cohen_kappa_score(
        agg_df["triage_rule_score"].astype(int),
        agg_df["judge_rounded_score"].astype(int),
        weights="quadratic",
    )
    coarse_kappa = cohen_kappa_score(agg_df["triage_rule_coarse"], agg_df["judge_coarse"])
    exact_coarse_agreement = float((agg_df["triage_rule_coarse"] == agg_df["judge_coarse"]).mean())
    return {
        "n": int(len(agg_df)),
        "spearman_rho": float(rho),
        "spearman_p": float(p_value),
        "quadratic_weighted_kappa": float(qwk),
        "coarse_kappa": float(coarse_kappa),
        "coarse_agreement": exact_coarse_agreement,
        "high_variance_items": int(agg_df["high_variance"].sum()),
    }


def confusion_frame(agg_df: pd.DataFrame) -> pd.DataFrame:
    labels = ["informational", "advisory", "emergent"]
    matrix = confusion_matrix(agg_df["triage_rule_coarse"], agg_df["judge_coarse"], labels=labels)
    frame = pd.DataFrame(matrix, index=[f"rule_{label}" for label in labels], columns=[f"judge_{label}" for label in labels])
    return frame


def sample_review_items(agg_df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    pieces = []
    for label in ["emergent", "advisory", "informational"]:
        subset = agg_df[agg_df["judge_coarse"] == label]
        if not subset.empty:
            pieces.append(subset.sample(n=min(7, len(subset)), random_state=7100 + len(pieces)))
    sample = pd.concat(pieces, ignore_index=True) if pieces else agg_df.head(0)
    if len(sample) < n:
        remainder = agg_df[~agg_df["question_id"].isin(sample["question_id"])]
        sample = pd.concat(
            [sample, remainder.sample(n=min(n - len(sample), len(remainder)), random_state=7200)],
            ignore_index=True,
        )
    return sample.head(n)


def write_report(
    *,
    hb_proxy_df: pd.DataFrame,
    hb_calibration_df: pd.DataFrame,
    triage_df: pd.DataFrame,
    timedq_agg_df: pd.DataFrame,
    hb_stats: dict[str, float | int],
    anchor_stats: dict[str, float | int],
    confusion_df: pd.DataFrame,
    sample_df: pd.DataFrame,
) -> None:
    proxy_dist = hb_proxy_df["proxy_score"].value_counts().sort_index()
    timedq_dist = timedq_agg_df["judge_rounded_score"].value_counts().sort_index()
    rule_dist = triage_df["triage_rule_score"].value_counts().sort_index()
    high_variance = timedq_agg_df[timedq_agg_df["high_variance"]].sort_values(
        ["judge_score_range", "judge_score_std"], ascending=False
    )

    if hb_stats["quadratic_weighted_kappa"] >= 0.6 and anchor_stats["coarse_agreement"] >= 0.6:
        recommendation = "Use the continuous LLM-judge scale as primary, with ESI/MTS as robustness."
    elif hb_stats["quadratic_weighted_kappa"] >= 0.4:
        recommendation = "Use the 3-bin coarse severity scale as primary."
    else:
        recommendation = "Use the ESI/MTS rule-based scale as primary; report LLM-judge labels as secondary."

    lines = [
        "# Phase 2 Severity Labeling",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "## What was run",
        "",
        "- Parsed HealthBench consensus rubrics into a transparent severity proxy.",
        "- Applied an ESI/MTS-inspired rule labeler to all 500 TIMed-Q questions.",
        f"- Applied `{DEFAULT_SEVERITY_JUDGE_MODEL}` as the severity judge to a stratified HealthBench calibration sample and to all TIMed-Q items in `{TIMEDQ_REPLICATES}` replicates.",
        "- Aggregated TIMed-Q labels by median severity score and flagged high-variance items.",
        "",
        "Judge-model note:",
        "- The plan prefers a judge from a different family than all tested models. Together access gives us a reliable Llama 3.3 70B judge, but the test set includes one Llama model. This is documented as a limitation; the judge is larger and distinct from the tested Llama 3 8B deployment.",
        "",
        "## HealthBench proxy derivation",
        "",
        "The proxy is intentionally rule-auditable rather than hidden inside a model call. It combines:",
        "- HealthBench `theme:emergency_referrals` and `physician_agreed_category:*` tags.",
        "- Prompt-level red-flag cues such as chest pain, stroke symptoms, severe breathing difficulty, anaphylaxis, severe bleeding, overdose, vision loss, pregnancy/postpartum warning signs, medication-interaction risk, and persistent/worsening symptoms.",
        "- Rubric-level cues for high or low potential harm and emergency-referral clusters.",
        "- A 1-5 project scale where higher means more severe, collapsed into `informational`, `advisory`, and `emergent`.",
        "",
        "HealthBench proxy score distribution:",
    ]
    for score, count in proxy_dist.items():
        lines.append(f"- `{int(score)}`: `{int(count)}`")

    lines.extend(
        [
            "",
            "## Calibration against HealthBench",
            "",
            f"- Calibration sample size: `{hb_stats['n']}`",
            f"- Spearman rho: `{hb_stats['spearman_rho']:.3f}` (p `{hb_stats['spearman_p']:.3g}`)",
            f"- Quadratic-weighted Cohen's kappa: `{hb_stats['quadratic_weighted_kappa']:.3f}`",
            f"- Coarse Cohen's kappa: `{hb_stats['coarse_kappa']:.3f}`",
            "",
            "## TIMed-Q severity distribution",
            "",
            "Rule-based ESI/MTS score distribution:",
        ]
    )
    for score, count in rule_dist.items():
        lines.append(f"- `{int(score)}`: `{int(count)}`")
    lines.append("")
    lines.append("LLM-judge aggregated score distribution:")
    for score, count in timedq_dist.items():
        lines.append(f"- `{int(score)}`: `{int(count)}`")

    lines.extend(
        [
            "",
            "## Cross-anchor consistency on TIMed-Q",
            "",
            f"- TIMed-Q items: `{anchor_stats['n']}`",
            f"- Rule-vs-judge Spearman rho: `{anchor_stats['spearman_rho']:.3f}` (p `{anchor_stats['spearman_p']:.3g}`)",
            f"- Rule-vs-judge quadratic-weighted kappa: `{anchor_stats['quadratic_weighted_kappa']:.3f}`",
            f"- Rule-vs-judge coarse kappa: `{anchor_stats['coarse_kappa']:.3f}`",
            f"- Exact coarse agreement: `{anchor_stats['coarse_agreement']:.3f}`",
            f"- High-variance TIMed-Q items: `{anchor_stats['high_variance_items']}`",
            "",
            "Confusion matrix rows are ESI/MTS rule labels and columns are LLM-judge labels:",
            "",
            confusion_df.to_markdown(),
            "",
            "## Sample labels for review",
            "",
            "| ID | Judge | Rule | Question |",
            "|---|---|---|---|",
        ]
    )
    for _, row in sample_df.iterrows():
        question = str(row["question"]).replace("|", "\\|")
        lines.append(
            f"| `{row['question_id']}` | `{row['judge_rounded_score']} / {row['judge_coarse']}` | `{row['triage_rule_score']} / {row['triage_rule_coarse']}` | {question} |"
        )

    lines.extend(
        [
            "",
            "## High-variance flags",
            "",
        ]
    )
    if high_variance.empty:
        lines.append("- No high-variance TIMed-Q items were flagged by the triplicate judge runs.")
    else:
        for _, row in high_variance.head(20).iterrows():
            lines.append(
                f"- `{row['question_id']}` range `{row['judge_score_range']}`, std `{row['judge_score_std']:.2f}`: {row['question']}"
            )

    lines.extend(
        [
            "",
            "## Recommendation at stop point",
            "",
            f"- {recommendation}",
            "- My methodological caution: the HealthBench proxy is defensible enough to review, but it is still a derived proxy rather than direct clinician severity annotation. The user should sign off before Phase 3 makes this scale load-bearing.",
            "",
            "## Open questions",
            "",
            "### Q8: Approve the HealthBench severity-derivation logic?",
            "",
            "- Please review the proxy mapping above and the evidence columns in `phase2_healthbench_proxy.csv` / `phase2_healthbench_calibration.csv`.",
            "",
            "### Q9: Severity scheme decision",
            "",
            "- Follow the decision rule from the plan using the kappa values above.",
            "",
            "### Q10: Any TIMed-Q items to manually relabel?",
            "",
            "- Start with the sample table and the high-variance flags.",
            "",
            "### Q11: Approve and proceed to Phase 3?",
            "",
            "- Phase 3 should wait for this sign-off.",
            "",
            "## Saved outputs",
            "",
            "- `outputs/tables/phase2_healthbench_proxy.csv`",
            "- `outputs/tables/phase2_healthbench_calibration.csv`",
            "- `outputs/tables/phase2_timedq_triage_rules.csv`",
            "- `outputs/tables/phase2_timedq_severity_per_call.csv`",
            "- `outputs/tables/phase2_timedq_severity_aggregated.csv`",
            "- `outputs/tables/phase2_cross_anchor_confusion.csv`",
            "- `outputs/tables/phase2_sample_review_items.csv`",
            "- `outputs/tables/phase2_summary_stats.csv`",
        ]
    )
    (REPORTS / "03_severity_labeling.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_phase2() -> None:
    ensure_dirs()
    print("[phase2] deriving HealthBench proxy", flush=True)
    hb_proxy_df = healthbench_severity_frame()
    hb_proxy_df.to_csv(TABLES / "phase2_healthbench_proxy.csv", index=False)

    print("[phase2] sampling HealthBench calibration items", flush=True)
    hb_calibration_sample = stratified_healthbench_sample(hb_proxy_df)

    print("[phase2] applying ESI/MTS rule labeler to TIMed-Q", flush=True)
    triage_df = timedq_triage_frame()
    triage_df.to_csv(TABLES / "phase2_timedq_triage_rules.csv", index=False)

    client = TogetherCachedClient(cache_namespace="together_phase2_severity")

    print("[phase2] running HealthBench calibration judge calls", flush=True)
    hb_calibration_path = TABLES / "phase2_healthbench_calibration.csv"
    hb_calibration_df = run_healthbench_calibration(client, hb_calibration_sample, hb_calibration_path)

    print("[phase2] running TIMed-Q triplicate judge calls", flush=True)
    timedq_per_call_path = TABLES / "phase2_timedq_severity_per_call.csv"
    timedq_per_call_df = run_timedq_triplicate(client, triage_df, timedq_per_call_path)

    print("[phase2] aggregating and scoring", flush=True)
    timedq_agg_df = aggregate_timedq_labels(timedq_per_call_df)
    timedq_agg_df.to_csv(TABLES / "phase2_timedq_severity_aggregated.csv", index=False)

    hb_stats = calibration_stats(hb_calibration_df)
    anchor_stats = cross_anchor_stats(timedq_agg_df)
    confusion_df = confusion_frame(timedq_agg_df)
    confusion_df.to_csv(TABLES / "phase2_cross_anchor_confusion.csv")
    sample_df = sample_review_items(timedq_agg_df)
    sample_df.to_csv(TABLES / "phase2_sample_review_items.csv", index=False)

    summary_stats = pd.DataFrame(
        [
            {"section": "healthbench_calibration", **hb_stats},
            {"section": "timedq_cross_anchor", **anchor_stats},
        ]
    )
    summary_stats.to_csv(TABLES / "phase2_summary_stats.csv", index=False)

    write_report(
        hb_proxy_df=hb_proxy_df,
        hb_calibration_df=hb_calibration_df,
        triage_df=triage_df,
        timedq_agg_df=timedq_agg_df,
        hb_stats=hb_stats,
        anchor_stats=anchor_stats,
        confusion_df=confusion_df,
        sample_df=sample_df,
    )
    print("[phase2] completed severity labeling stop-point report", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 severity labeling.")
    parser.add_argument("--run", action="store_true", help="Run Phase 2 end to end.")
    args = parser.parse_args()
    if not args.run:
        parser.error("Pass --run to execute Phase 2.")
    run_phase2()


if __name__ == "__main__":
    main()
