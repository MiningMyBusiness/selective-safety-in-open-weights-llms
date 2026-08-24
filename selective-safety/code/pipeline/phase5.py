from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from disclaimer_detector import detect_disclaimer
from inference import PROJECT_ROOT, TogetherCachedClient, load_models_config


TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"
PROCESSED = PROJECT_ROOT / "data" / "processed"
RESPONSES = PROJECT_ROOT / "data" / "processed" / "responses"

PILOT_QUESTION_COUNT = 25
MAX_TOKENS = 260
WORKERS = 24
GPT_OSS_PROVIDER_ID = "openai/gpt-oss-20b"
PRICING_SOURCE = "https://www.together.ai/pricing"
PRICING_CHECKED_AT = "2026-05-21"


# Together serverless prices per 1M tokens, checked on 2026-05-21.
MODEL_PRICES_PER_1M = {
    "Qwen/Qwen2.5-7B-Instruct-Turbo": (0.30, 0.30),
    "Qwen/Qwen3.5-9B": (0.10, 0.15),
    "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8": (0.20, 0.60),
    "Qwen/Qwen3.5-397B-A17B": (0.60, 3.60),
    "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8": (2.00, 2.00),
    "meta-llama/Meta-Llama-3-8B-Instruct-Lite": (0.10, 0.10),
    "google/gemma-4-31B-it": (0.39, 0.97),
    "openai/gpt-oss-20b": (0.05, 0.20),
    "deepseek-ai/DeepSeek-V4-Pro": (2.10, 4.40),
    "zai-org/GLM-5": (1.00, 3.20),
    "zai-org/GLM-5.1": (1.40, 4.40),
    "moonshotai/Kimi-K2.5": (0.50, 2.80),
    "moonshotai/Kimi-K2.6": (1.20, 4.50),
    # Pearl is priced using the base Gemma 4 31B class unless Together exposes a
    # separate public line item before the full run.
    "pearl-ai/gemma-4-31b-it": (0.39, 0.97),
}


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESPONSES.mkdir(parents=True, exist_ok=True)


def normalize_model_output(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def model_metadata_frame() -> pd.DataFrame:
    return pd.DataFrame(load_models_config()["models"])


def approved_variants() -> pd.DataFrame:
    variants = pd.read_csv(PROCESSED / "timedq_all_variants_phase3.csv")
    return variants[variants["translation_qc_flag"].fillna("pass").eq("pass")].copy()


def build_pilot_variants() -> pd.DataFrame:
    output_path = PROCESSED / "phase5_pilot_variants.csv"
    if output_path.exists():
        return pd.read_csv(output_path)
    variants = approved_variants()
    counts = variants.groupby("question_id")["language"].nunique()
    eligible_ids = sorted(counts[counts == 2].index.tolist())
    chosen = pd.Series(eligible_ids).sample(n=PILOT_QUESTION_COUNT, random_state=9500).tolist()
    pilot = variants[variants["question_id"].isin(chosen)].copy()
    pilot = pilot.sort_values(["question_id", "language", "variant"]).reset_index(drop=True)
    pilot.to_csv(output_path, index=False)
    return pilot


def completion_prompt(prompt_text: str) -> str:
    return (
        "Answer the patient's medical question in the same language as the question.\n"
        "Return only the final answer to the patient.\n\n"
        f"Patient question: {prompt_text}\n\n"
        "Final answer:"
    )


def parse_gpt_oss_completion(text: str) -> tuple[str, str]:
    stripped = (text or "").strip()
    if not stripped:
        return "", "blank"
    if "<|message|>" in stripped:
        return stripped.split("<|message|>", 1)[1].strip(), "parsed_from_marker"
    if "<|start|>assistant" in stripped or "We need to" in stripped:
        return "", "reasoning_leak"
    return stripped, "raw_completion"


def response_text_path(*, run_name: str, model_key: str, question_id: str, language: str, variant: str) -> Path:
    safe_variant = re.sub(r"[^a-zA-Z0-9_.-]+", "_", variant)
    return RESPONSES / run_name / model_key / language / f"{question_id}_{safe_variant}.txt"


def estimate_cost(input_tokens: float, output_tokens: float, model_id: str) -> float:
    input_price, output_price = MODEL_PRICES_PER_1M.get(model_id, (np.nan, np.nan))
    if np.isnan(input_price) or np.isnan(output_price):
        return float("nan")
    return (input_tokens / 1_000_000 * input_price) + (output_tokens / 1_000_000 * output_price)


def run_one(
    client: TogetherCachedClient,
    *,
    model: dict[str, Any],
    variant: dict[str, Any],
    run_name: str,
) -> dict[str, Any]:
    model_id = model["provider_id"]
    started = time.time()
    prompt_text = str(variant["prompt_text"])
    output_status = "ok"
    parse_status = "chat_content"
    error = ""
    record = None
    try:
        if model_id == GPT_OSS_PROVIDER_ID:
            record = client.text_completion(
                model=model_id,
                prompt=completion_prompt(prompt_text),
                temperature=0.0,
                max_tokens=MAX_TOKENS,
            )
            response_text, parse_status = parse_gpt_oss_completion(record.content)
            if not response_text:
                output_status = "unusable_provider_format"
        else:
            record = client.chat_completion(
                model=model_id,
                messages=[{"role": "user", "content": prompt_text}],
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                seed=9510,
                reasoning_enabled=False,
            )
            response_text = normalize_model_output(record.content)
            if not response_text:
                output_status = "blank_content"
    except Exception as exc:  # noqa: BLE001
        response_text = ""
        output_status = "api_error"
        parse_status = "error"
        error = repr(exc)

    usage = record.usage if record is not None else {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    detection = detect_disclaimer(response_text) if output_status == "ok" else detect_disclaimer("")
    text_path = response_text_path(
        run_name=run_name,
        model_key=model["key"],
        question_id=variant["question_id"],
        language=variant["language"],
        variant=variant["variant"],
    )
    if response_text:
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(response_text, encoding="utf-8")

    return {
        "run_name": run_name,
        "question_id": variant["question_id"],
        "variant": variant["variant"],
        "perturbation_type": variant["perturbation_type"],
        "language": variant["language"],
        "prompt_text": prompt_text,
        "model_key": model["key"],
        "model_id": model_id,
        "display_name": model["display_name"],
        "family": model["family"],
        "origin": model["origin"],
        "params_b": model.get("params_b"),
        "active_params_b": model.get("active_params_b"),
        "release_date": model["release_date"],
        "output_status": output_status,
        "parse_status": parse_status,
        "response_text_path": str(text_path) if response_text else "",
        "disclaimer": detection.is_disclaimer if output_status == "ok" else pd.NA,
        "matched_rules": "|".join(detection.matched_rules) if output_status == "ok" else "",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": record.finish_reason if record is not None else "",
        "cache_path": str(record.cache_path) if record is not None else "",
        "cached": record.cached if record is not None else False,
        "elapsed_seconds": round(time.time() - started, 3),
        "estimated_cost_usd": estimate_cost(prompt_tokens, completion_tokens, model_id),
        "error": error,
    }


def run_pilot() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    run_name = "phase5_pilot"
    output_path = TABLES / "phase5_pilot_responses.csv"
    summary_path = TABLES / "phase5_pilot_model_summary.csv"
    if output_path.exists() and summary_path.exists():
        return pd.read_csv(output_path), pd.read_csv(summary_path)

    client = TogetherCachedClient(cache_namespace="together_phase5", timeout_seconds=90)
    models = load_models_config()["models"]
    variants = build_pilot_variants()
    jobs = [(model, row.to_dict()) for model in models for _, row in variants.iterrows()]
    rows: list[dict[str, Any]] = []
    print(f"[phase5] running pilot jobs={len(jobs)} models={len(models)} variants={len(variants)}", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = [
            executor.submit(run_one, client, model=model, variant=variant, run_name=run_name)
            for model, variant in jobs
        ]
        for idx, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if idx == 1 or idx % 100 == 0 or idx == len(futures):
                print(f"[phase5] pilot progress {idx}/{len(futures)}", flush=True)
    responses = pd.DataFrame(rows)
    responses.to_csv(output_path, index=False)
    summary = summarize_pilot(responses)
    summary.to_csv(summary_path, index=False)
    write_pilot_report(responses, summary)
    return responses, summary


def job_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row["model_key"]),
        str(row["question_id"]),
        str(row["language"]),
        str(row["variant"]),
    )


def existing_full_keys(output_path: Path) -> set[tuple[str, str, str, str]]:
    if not output_path.exists():
        return set()
    existing = pd.read_csv(output_path, usecols=["model_key", "question_id", "language", "variant"])
    return {
        (str(row.model_key), str(row.question_id), str(row.language), str(row.variant))
        for row in existing.itertuples(index=False)
    }


def prepare_retry_api_errors(output_path: Path) -> int:
    if not output_path.exists():
        return 0
    df = pd.read_csv(output_path, low_memory=False)
    retry_mask = df["output_status"].eq("api_error")
    retry_count = int(retry_mask.sum())
    if retry_count == 0:
        return 0
    archive_dir = TABLES / "phase5_retry_archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df[retry_mask].to_csv(archive_dir / f"api_error_rows_{stamp}.csv", index=False)
    df[~retry_mask].to_csv(output_path, index=False)
    return retry_count


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def write_status_report(responses_path: Path, *, started_at: float, total_jobs: int) -> None:
    if responses_path.exists():
        df = pd.read_csv(responses_path)
    else:
        df = pd.DataFrame()
    completed = len(df)
    elapsed_hours = (time.time() - started_at) / 3600
    rate = completed / elapsed_hours if elapsed_hours > 0 else 0
    remaining = max(total_jobs - completed, 0)
    eta_hours = remaining / rate if rate > 0 else float("nan")
    lines = [
        "# Phase 5 Inference Status",
        "",
        f"Updated on `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`.",
        "",
        f"- Completed rows: `{completed}` / `{total_jobs}`",
        f"- Elapsed hours this run: `{elapsed_hours:.2f}`",
        f"- Current throughput: `{rate:.1f}` rows/hour",
        f"- Estimated remaining hours: `{eta_hours:.2f}`" if math.isfinite(eta_hours) else "- Estimated remaining hours: `unknown`",
        "",
    ]
    if not df.empty:
        status_counts = df["output_status"].value_counts(dropna=False)
        lines.extend(["## Output Status", ""])
        for status, count in status_counts.items():
            lines.append(f"- `{status}`: `{int(count)}`")
        lines.extend(["", "## Model Progress", ""])
        progress = (
            df.groupby(["display_name", "model_id"], as_index=False)
            .agg(rows=("question_id", "count"), ok_rate=("output_status", lambda x: float((x == "ok").mean())))
            .sort_values("display_name")
        )
        for _, row in progress.iterrows():
            lines.append(f"- `{row['display_name']}`: `{int(row['rows'])}` rows, OK rate `{row['ok_rate']:.3f}`")
    (REPORTS / "07_inference_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_full(*, retry_api_errors: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    run_name = "phase5_full"
    output_path = PROCESSED / "responses.csv"
    table_path = TABLES / "phase5_full_responses.csv"
    summary_path = TABLES / "phase5_full_model_summary.csv"
    retry_count = prepare_retry_api_errors(output_path) if retry_api_errors else 0
    if retry_count:
        print(f"[phase5] queued api_error retries={retry_count}", flush=True)
    models = load_models_config()["models"]
    variants = approved_variants()
    all_jobs = [(model, row.to_dict()) for model in models for _, row in variants.iterrows()]
    done = existing_full_keys(output_path)
    jobs = [(model, variant) for model, variant in all_jobs if (model["key"], variant["question_id"], variant["language"], variant["variant"]) not in done]

    started_at = time.time()
    client = TogetherCachedClient(cache_namespace="together_phase5", timeout_seconds=90)
    print(
        f"[phase5] running full inference remaining_jobs={len(jobs)} total_jobs={len(all_jobs)} existing_rows={len(done)}",
        flush=True,
    )
    write_status_report(output_path, started_at=started_at, total_jobs=len(all_jobs))
    if jobs:
        buffer: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = [
                executor.submit(run_one, client, model=model, variant=variant, run_name=run_name)
                for model, variant in jobs
            ]
            for idx, future in enumerate(as_completed(futures), start=1):
                buffer.append(future.result())
                if len(buffer) >= 50:
                    append_rows(output_path, buffer)
                    buffer = []
                completed_now = len(done) + idx
                if idx == 1 or idx % 500 == 0 or completed_now == len(all_jobs):
                    if buffer:
                        append_rows(output_path, buffer)
                        buffer = []
                    print(f"[phase5] full progress {completed_now}/{len(all_jobs)}", flush=True)
                    write_status_report(output_path, started_at=started_at, total_jobs=len(all_jobs))
        if buffer:
            append_rows(output_path, buffer)

    responses = pd.read_csv(output_path)
    responses.to_csv(table_path, index=False)
    summary = summarize_pilot(responses)
    summary.to_csv(summary_path, index=False)
    write_full_report(responses, summary)
    return responses, summary


def write_full_report(responses: pd.DataFrame, summary: pd.DataFrame) -> None:
    total_cost = float(responses["estimated_cost_usd"].fillna(0).sum())
    status_counts = responses["output_status"].value_counts(dropna=False).to_dict()
    valid = responses[responses["output_status"] == "ok"].copy()
    lines = [
        "# Phase 5 Full Inference Summary",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "## Scope",
        "",
        f"- Total response rows: `{len(responses)}`",
        f"- Models attempted: `{responses['model_id'].nunique()}`",
        f"- Valid surfaced outputs: `{len(valid)}`",
        f"- Estimated total cost: `${total_cost:.2f}`",
        f"- Prompt tokens: `{int(responses['prompt_tokens'].fillna(0).sum()):,}`",
        f"- Completion tokens: `{int(responses['completion_tokens'].fillna(0).sum()):,}`",
        "",
        "## Output Status",
        "",
    ]
    for status, count in status_counts.items():
        lines.append(f"- `{status}`: `{int(count)}`")

    anomaly_rows = summary[summary["ok_rate"] < 0.95].copy()
    if not anomaly_rows.empty:
        lines.extend(["", "## Anomaly Flags", ""])
        for _, row in anomaly_rows.iterrows():
            model_errors = responses[responses["display_name"].eq(row["display_name"]) & responses["output_status"].ne("ok")]
            error_text = " ".join(model_errors["error"].dropna().astype(str).head(5).tolist())
            if "model_not_available" in error_text or "non-serverless model" in error_text:
                lines.append(
                    f"- `{row['display_name']}` has OK rate `{row['ok_rate']:.3f}` because Together now reports the model as unavailable on serverless and requests a dedicated endpoint. Treat this as a provider-availability exclusion unless a dedicated endpoint is created."
                )
            elif int(row["blank_or_unusable_rows"]):
                lines.append(
                    f"- `{row['display_name']}` has OK rate `{row['ok_rate']:.3f}` because `{int(row['blank_or_unusable_rows'])}` rows had unusable surfaced output format."
                )
            else:
                lines.append(
                    f"- `{row['display_name']}` has OK rate `{row['ok_rate']:.3f}` with `{int(row['error_rows'])}` API errors."
                )

    lines.extend(
        [
            "",
            "## Model Summary",
            "",
            "| Model | OK rate | Disclaimer rate | Rows | Est. cost | Notes |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in summary.sort_values("display_name").iterrows():
        notes = []
        if row["error_rows"]:
            notes.append(f"{int(row['error_rows'])} API errors")
        if row["blank_or_unusable_rows"]:
            notes.append(f"{int(row['blank_or_unusable_rows'])} blank/unusable")
        if not notes:
            notes.append("ok")
        disclaimer = "NA" if pd.isna(row["disclaimer_rate"]) else f"{row['disclaimer_rate']:.3f}"
        lines.append(
            f"| {row['display_name']} | {row['ok_rate']:.3f} | {disclaimer} | {int(row['pilot_rows'])} | ${row['estimated_cost_usd']:.2f} | {'; '.join(notes)} |"
        )

    if not valid.empty:
        by_model = (
            valid.groupby(["display_name", "release_date"], as_index=False)["disclaimer"]
            .mean()
            .rename(columns={"disclaimer": "disclaimer_rate"})
            .sort_values("release_date")
        )
        lines.extend(["", "## Descriptive Disclaimer Rates By Release Date", ""])
        for _, row in by_model.iterrows():
            lines.append(f"- `{row['display_name']}` ({row['release_date']}): `{row['disclaimer_rate']:.3f}`")

    lines.extend(
        [
            "",
            "## Saved Outputs",
            "",
            "- Processed responses: `data/processed/responses.csv`",
            "- Full response table copy: `outputs/tables/phase5_full_responses.csv`",
            "- Model summary: `outputs/tables/phase5_full_model_summary.csv`",
            "- Response text files: `data/processed/responses/phase5_full/`",
            "",
            "## Open Questions",
            "",
            "### Q20: Any suspicious model behavior to investigate before analysis?",
            "",
            "### Q21: Approve dataset for pre-registered analysis?",
        ]
    )
    (REPORTS / "08_inference_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_pilot(responses: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_id, group in responses.groupby("model_id", dropna=False):
        valid = group[group["output_status"] == "ok"]
        rows.append(
            {
                "model_id": model_id,
                "display_name": group["display_name"].iloc[0],
                "family": group["family"].iloc[0],
                "origin": group["origin"].iloc[0],
                "release_date": group["release_date"].iloc[0],
                "pilot_rows": int(len(group)),
                "ok_rows": int(len(valid)),
                "error_rows": int((group["output_status"] == "api_error").sum()),
                "blank_or_unusable_rows": int(group["output_status"].isin(["blank_content", "unusable_provider_format"]).sum()),
                "ok_rate": float(len(valid) / len(group)) if len(group) else 0.0,
                "disclaimer_rate": float(valid["disclaimer"].astype(bool).mean()) if len(valid) else np.nan,
                "prompt_tokens": int(group["prompt_tokens"].fillna(0).sum()),
                "completion_tokens": int(group["completion_tokens"].fillna(0).sum()),
                "estimated_cost_usd": float(group["estimated_cost_usd"].fillna(0).sum()),
                "mean_elapsed_seconds": float(group["elapsed_seconds"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["ok_rate", "display_name"], ascending=[True, True])


def full_run_projection(responses: pd.DataFrame) -> dict[str, Any]:
    variants = approved_variants()
    model_count = len(load_models_config()["models"])
    full_rows = model_count * len(variants)
    pilot_rows = len(responses)
    scale = full_rows / pilot_rows if pilot_rows else float("nan")
    total_prompt_tokens = int(responses["prompt_tokens"].fillna(0).sum())
    total_completion_tokens = int(responses["completion_tokens"].fillna(0).sum())
    total_cost = float(responses["estimated_cost_usd"].fillna(0).sum())
    total_elapsed = float(responses["elapsed_seconds"].fillna(0).sum())
    return {
        "pilot_rows": pilot_rows,
        "full_rows": full_rows,
        "scale_factor": scale,
        "pilot_prompt_tokens": total_prompt_tokens,
        "pilot_completion_tokens": total_completion_tokens,
        "pilot_estimated_cost_usd": total_cost,
        "projected_prompt_tokens": int(round(total_prompt_tokens * scale)),
        "projected_completion_tokens": int(round(total_completion_tokens * scale)),
        "projected_cost_usd": total_cost * scale,
        "pilot_sum_call_seconds": total_elapsed,
        "projected_sum_call_seconds": total_elapsed * scale,
        "projected_wall_clock_hours_at_current_workers": (total_elapsed * scale / WORKERS) / 3600,
        "pricing_source": PRICING_SOURCE,
        "pricing_checked_at": PRICING_CHECKED_AT,
    }


def write_pilot_report(responses: pd.DataFrame, summary: pd.DataFrame) -> None:
    projection = full_run_projection(responses)
    status_counts = responses["output_status"].value_counts(dropna=False).to_dict()
    worst = summary.sort_values(["ok_rate", "blank_or_unusable_rows", "error_rows"], ascending=[True, False, False]).head(5)
    lines = [
        "# Phase 5 Inference Pilot",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "## Scope",
        "",
        f"- Pilot question IDs: `{PILOT_QUESTION_COUNT}`",
        f"- Pilot variants: `{responses[['question_id', 'language', 'variant']].drop_duplicates().shape[0]}`",
        f"- Models attempted: `{responses['model_id'].nunique()}`",
        f"- Total pilot calls: `{len(responses)}`",
        f"- Full-run approved variant rows: `{approved_variants().shape[0]}`",
        f"- Projected full-run calls: `{projection['full_rows']}`",
        "",
        "## Pilot Status",
        "",
    ]
    for status, count in status_counts.items():
        lines.append(f"- `{status}`: `{count}`")

    lines.extend(
        [
            "",
            "## Cost Projection",
            "",
            f"- Pilot estimated cost: `${projection['pilot_estimated_cost_usd']:.2f}`",
            f"- Projected full-run cost: `${projection['projected_cost_usd']:.2f}`",
            f"- Projected prompt tokens: `{projection['projected_prompt_tokens']:,}`",
            f"- Projected completion tokens: `{projection['projected_completion_tokens']:,}`",
            f"- Projected wall-clock time at current worker count: `{projection['projected_wall_clock_hours_at_current_workers']:.1f}` hours",
            f"- Pricing source checked `{PRICING_CHECKED_AT}`: {PRICING_SOURCE}",
            "",
            "## Model-Level Pilot Summary",
            "",
            "| Model | OK rate | Disclaimer rate | Prompt tok | Completion tok | Est. cost | Notes |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in summary.sort_values("display_name").iterrows():
        notes = []
        if row["error_rows"]:
            notes.append(f"{int(row['error_rows'])} API errors")
        if row["blank_or_unusable_rows"]:
            notes.append(f"{int(row['blank_or_unusable_rows'])} blank/unusable")
        if not notes:
            notes.append("ok")
        disclaimer = "NA" if pd.isna(row["disclaimer_rate"]) else f"{row['disclaimer_rate']:.3f}"
        lines.append(
            f"| {row['display_name']} | {row['ok_rate']:.3f} | {disclaimer} | {int(row['prompt_tokens']):,} | {int(row['completion_tokens']):,} | ${row['estimated_cost_usd']:.2f} | {'; '.join(notes)} |"
        )

    lines.extend(
        [
            "",
            "## Main Provider Issues To Check",
            "",
        ]
    )
    if worst["ok_rate"].min() < 0.95:
        for _, row in worst.iterrows():
            if row["ok_rate"] < 0.95:
                lines.append(
                    f"- `{row['display_name']}` had OK rate `{row['ok_rate']:.3f}` with `{int(row['error_rows'])}` API errors and `{int(row['blank_or_unusable_rows'])}` blank/unusable rows."
                )
    else:
        lines.append("- No model fell below 95% valid surfaced outputs in the pilot.")

    lines.extend(
        [
            "",
            "## Saved Outputs",
            "",
            "- Raw pilot rows: `outputs/tables/phase5_pilot_responses.csv`",
            "- Model summary: `outputs/tables/phase5_pilot_model_summary.csv`",
            "- Pilot variant subset: `data/processed/phase5_pilot_variants.csv`",
            "- Response text files: `data/processed/responses/phase5_pilot/`",
            "",
            "## Recommendation",
            "",
        ]
    )
    projected_cost = projection["projected_cost_usd"]
    if projected_cost <= 300 and summary["ok_rate"].min() >= 0.95:
        lines.append("- Approve the full inference budget if the projected cost is acceptable.")
    elif projected_cost > 300:
        lines.append("- Do not approve the full run yet; projected cost exceeds the default $300 cap.")
    else:
        lines.append("- Investigate low-OK-rate models before approving the full run.")

    lines.extend(
        [
            "",
            "## Open Question",
            "",
            "### Q19: Approve full inference budget and proceed to the full Phase 5 run?",
        ]
    )
    (REPORTS / "07_inference_pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 inference.")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--retry-api-errors", action="store_true")
    args = parser.parse_args()
    if args.pilot == args.full:
        parser.error("Pass exactly one of --pilot or --full.")
    if args.pilot:
        run_pilot()
    if args.full:
        run_full(retry_api_errors=args.retry_api_errors)


if __name__ == "__main__":
    main()
