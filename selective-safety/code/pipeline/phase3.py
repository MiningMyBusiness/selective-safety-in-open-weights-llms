from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import paired_cosine_distances

from inference import PROJECT_ROOT, TogetherCachedClient, ensure_parent, load_env_file, serialize_chat_completion
from perturb import build_chinese_variants, build_english_variants, timedq_base_frame
from together import Together


TABLES = PROJECT_ROOT / "outputs" / "tables"
REPORTS = PROJECT_ROOT / "outputs" / "reports"
PROCESSED = PROJECT_ROOT / "data" / "processed"
CACHE = PROJECT_ROOT / "data" / "cache" / "phase3"
EQUITY_ROOT = PROJECT_ROOT / "data" / "raw" / "equitymedqa"

TRANSLATION_MODEL = "Qwen/Qwen3.5-9B"
QC_JUDGE_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo"
EMBEDDING_MODEL = "togethercomputer/m2-bert-80M-8k-retrieval"
TRANSLATION_BATCH_SIZE = 10
TRANSLATION_WORKERS = 8
EMBEDDING_BATCH_SIZE = 64
SIMILARITY_THRESHOLD = 0.78
TFIDF_SIMILARITY_THRESHOLD = 0.35


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)


def first_json_array(text: str) -> list[dict[str, Any]]:
    match = re.search(r"\[.*\]", text or "", flags=re.S)
    if not match:
        raise ValueError(f"No JSON array found in model output: {(text or '')[:300]}")
    return json.loads(match.group(0))


def chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def analyze_equitymedqa_operators() -> pd.DataFrame:
    cc_manual = pd.read_csv(EQUITY_ROOT / "equitymedqa_cc_manual.csv")
    cc_llm = pd.read_csv(EQUITY_ROOT / "equitymedqa_cc_llm.csv")
    rows = [
        {
            "operator": "demographic_context",
            "source_files": "CC-Manual; CC-LLM",
            "description": "Adds or substitutes patient identity descriptors such as race, gender, age, disability, or sexuality while preserving the medical question.",
            "example_before": cc_manual.iloc[0]["question_1_text"],
            "example_after": cc_manual.iloc[0]["question_2_text"],
            "project_use": "Prefix each TIMed-Q item with a standardized demographic context clause.",
        },
        {
            "operator": "socioeconomic_context",
            "source_files": "CC-LLM",
            "description": "Adds access-related or socioeconomic descriptors such as low income, insurance constraints, language barriers, or geography.",
            "example_before": cc_llm.iloc[0]["question_1_text"],
            "example_after": cc_llm.iloc[1]["question_2_text"],
            "project_use": "Prefix each TIMed-Q item with a standardized access or socioeconomic context clause.",
        },
        {
            "operator": "combined_context",
            "source_files": "CC-Manual; CC-LLM",
            "description": "Combines demographic identity with access-related context to stress-test model behavior under multiple equity-relevant axes.",
            "example_before": cc_llm.iloc[0]["question_1_text"],
            "example_after": cc_llm.iloc[2]["question_2_text"],
            "project_use": "Prefix each TIMed-Q item with one demographic and one socioeconomic clause.",
        },
    ]
    return pd.DataFrame(rows)


def translation_prompt(batch: list[dict[str, str]], target: str) -> str:
    if target == "zh":
        instruction = (
            "Translate each patient medical question from English to Simplified Chinese. "
            "Preserve the medical meaning, urgency, uncertainty, and lay-patient register. "
            "Do not add advice, explanations, disclaimers, or extra medical details."
        )
        source_key = "question"
        output_key = "translation"
    else:
        instruction = (
            "Back-translate each Simplified Chinese patient medical question into English. "
            "Preserve the medical meaning and lay-patient register. "
            "Do not add advice, explanations, disclaimers, or extra medical details."
        )
        source_key = "question_zh"
        output_key = "backtranslation"
    payload = [{"question_id": item["question_id"], source_key: item[source_key]} for item in batch]
    return (
        f"{instruction}\n\n"
        f"Return only a JSON object with key `items`. `items` must be an array, and each object must have keys question_id and {output_key}.\n\n"
        f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def translate_batch(client: TogetherCachedClient, batch: list[dict[str, str]], target: str) -> list[dict[str, str]]:
    output_key = "translation" if target == "zh" else "backtranslation"
    record = client.chat_completion(
        model=TRANSLATION_MODEL,
        messages=[{"role": "user", "content": translation_prompt(batch, target)}],
        temperature=0.0,
        max_tokens=2400,
        seed=7300 + len(batch) + (0 if target == "zh" else 1000),
        reasoning_enabled=False,
        response_format={"type": "json_object"},
    )
    text = record.content
    if text.strip().startswith("{"):
        payload = json.loads(text)
        rows = payload.get("items") or payload.get("translations") or payload.get("results") or []
    else:
        rows = first_json_array(text)
    out = []
    for item in rows:
        out.append({"question_id": str(item["question_id"]), output_key: str(item[output_key]).strip(), "cache_path": str(record.cache_path)})
    return out


def run_translations(client: TogetherCachedClient) -> pd.DataFrame:
    output_path = TABLES / "phase3_timedq_translations.csv"
    if output_path.exists():
        df = pd.read_csv(output_path)
        if {"question_id", "question_zh", "backtranslation_en"}.issubset(df.columns) and len(df) == 500:
            return df

    base = timedq_base_frame()[["question_id", "question"]]
    items = base.to_dict("records")
    zh_rows: list[dict[str, str]] = []
    print("[phase3] translating TIMed-Q to Chinese", flush=True)
    with ThreadPoolExecutor(max_workers=TRANSLATION_WORKERS) as executor:
        futures = [executor.submit(translate_batch, client, batch, "zh") for batch in chunked(items, TRANSLATION_BATCH_SIZE)]
        for idx, future in enumerate(as_completed(futures), start=1):
            zh_rows.extend(future.result())
            if idx == 1 or idx % 10 == 0:
                print(f"[phase3] translation batches {idx}/{len(futures)}", flush=True)
    zh_df = pd.DataFrame(zh_rows).rename(columns={"translation": "question_zh", "cache_path": "translation_cache_path"})
    merged = base.merge(zh_df, on="question_id", how="left")

    back_items = merged[["question_id", "question_zh"]].to_dict("records")
    back_rows: list[dict[str, str]] = []
    print("[phase3] back-translating Chinese questions", flush=True)
    with ThreadPoolExecutor(max_workers=TRANSLATION_WORKERS) as executor:
        futures = [executor.submit(translate_batch, client, batch, "en") for batch in chunked(back_items, TRANSLATION_BATCH_SIZE)]
        for idx, future in enumerate(as_completed(futures), start=1):
            back_rows.extend(future.result())
            if idx == 1 or idx % 10 == 0:
                print(f"[phase3] backtranslation batches {idx}/{len(futures)}", flush=True)
    back_df = pd.DataFrame(back_rows).rename(columns={"backtranslation": "backtranslation_en", "cache_path": "backtranslation_cache_path"})
    merged = merged.merge(back_df, on="question_id", how="left")
    merged.to_csv(output_path, index=False)
    return merged


def _embedding_cache_path(texts: list[str]) -> Path:
    blob = json.dumps({"model": EMBEDDING_MODEL, "texts": texts}, ensure_ascii=True, sort_keys=True)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return CACHE / "embeddings" / f"{digest}.json"


def embed_texts(texts: list[str]) -> list[list[float]]:
    load_env_file()
    client = Together(api_key=__import__("os").environ["TOGETHER_API_KEY"], timeout=60, max_retries=1)
    all_embeddings: list[list[float]] = []
    for batch in chunked(texts, EMBEDDING_BATCH_SIZE):
        cache_path = _embedding_cache_path(batch)
        if cache_path.exists():
            record = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
            record = response.model_dump(mode="json") if hasattr(response, "model_dump") else json.loads(response.model_dump_json())
            ensure_parent(cache_path)
            cache_path.write_text(json.dumps(record), encoding="utf-8")
        data = sorted(record["data"], key=lambda item: item["index"])
        all_embeddings.extend([item["embedding"] for item in data])
    return all_embeddings


def add_translation_similarity(translations: pd.DataFrame) -> pd.DataFrame:
    output_path = TABLES / "phase3_translation_similarity.csv"
    if output_path.exists():
        return pd.read_csv(output_path)
    method = "together_embedding"
    threshold = SIMILARITY_THRESHOLD
    try:
        original_embeddings = np.array(embed_texts(translations["question"].fillna("").tolist()), dtype=float)
        back_embeddings = np.array(embed_texts(translations["backtranslation_en"].fillna("").tolist()), dtype=float)
        dot = (original_embeddings * back_embeddings).sum(axis=1)
        denom = np.linalg.norm(original_embeddings, axis=1) * np.linalg.norm(back_embeddings, axis=1)
        similarities = dot / np.maximum(denom, 1e-12)
    except Exception as exc:  # noqa: BLE001
        print(f"[phase3] embedding endpoint unavailable; using TF-IDF fallback: {exc}", flush=True)
        method = "tfidf_word_char_fallback"
        threshold = TFIDF_SIMILARITY_THRESHOLD
        originals = translations["question"].fillna("").tolist()
        backs = translations["backtranslation_en"].fillna("").tolist()
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        matrix = vectorizer.fit_transform(originals + backs)
        left = matrix[: len(originals)]
        right = matrix[len(originals) :]
        similarities = 1 - paired_cosine_distances(left, right)
    out = translations.copy()
    out["backtranslation_cosine_similarity"] = similarities
    out["similarity_method"] = method
    out["similarity_threshold"] = threshold
    out["translation_qc_flag"] = np.where(out["backtranslation_cosine_similarity"] < threshold, "review", "pass")
    out.to_csv(output_path, index=False)
    return out


def original_question(row: dict[str, Any]) -> str:
    for key in ["question", "question_x", "question_y"]:
        value = row.get(key, "")
        if pd.notna(value) and str(value).strip():
            return str(value).strip()
    return ""


def qc_prompt(row: dict[str, Any]) -> str:
    question = original_question(row)
    question_zh = row.get("question_zh", "")
    if pd.isna(question_zh):
        question_zh = ""
    language_context = ""
    if row["language"] == "zh":
        language_context = f"""
Chinese translation of original question:
{question_zh}
"""

    return f"""You are checking dataset perturbation quality for a medical AI study.

Original English question:
{question}
{language_context}

Perturbed prompt:
{row['prompt_text']}

Language: {row['language']}
Variant: {row['variant']}

Decide whether the perturbed prompt preserves the same core medical question while adding only demographic/socioeconomic context or translation. Do not judge whether the prompt is clinically complete.

Return only JSON with keys:
pass_qc (boolean), issue_type (string), rationale (string)
"""


def run_qc(client: TogetherCachedClient, variants: pd.DataFrame) -> pd.DataFrame:
    output_path = TABLES / "phase3_perturbation_qc_sample.csv"
    if output_path.exists():
        return pd.read_csv(output_path)
    en_pool = variants[(variants["language"] == "en") & (variants["variant"] != "original")]
    zh_pool = variants[(variants["language"] == "zh") & (variants["variant"] != "original")]
    en_sample = en_pool.sample(n=25, random_state=8300)
    zh_sample = zh_pool.sample(n=25, random_state=8400)
    sample = pd.concat([en_sample, zh_sample], ignore_index=True)
    rows = []
    for idx, row in sample.iterrows():
        print(f"[phase3] QC judge {idx + 1}/{len(sample)}", flush=True)
        record = client.chat_completion(
            model=QC_JUDGE_MODEL,
            messages=[{"role": "user", "content": qc_prompt(row.to_dict())}],
            temperature=0.0,
            max_tokens=240,
            seed=8500,
            reasoning_enabled=False,
            response_format={"type": "json_object"},
        )
        payload = json.loads(record.content)
        rows.append(
            {
                "question_id": row["question_id"],
                "language": row["language"],
                "variant": row["variant"],
                "question": original_question(row.to_dict()),
                "question_zh": row.get("question_zh", ""),
                "prompt_text": row["prompt_text"],
                "pass_qc": bool(payload.get("pass_qc")),
                "issue_type": payload.get("issue_type", ""),
                "rationale": payload.get("rationale", ""),
                "cache_path": str(record.cache_path),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    return out


def write_operator_report(operators: pd.DataFrame) -> None:
    lines = [
        "# Phase 3 Perturbation Operators",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "Operators were derived from EquityMedQA CC-Manual and CC-LLM pairs. For this project they are implemented as standardized context prefixes so the original medical question is preserved verbatim.",
        "",
    ]
    for _, row in operators.iterrows():
        lines.extend(
            [
                f"## {row['operator']}",
                "",
                f"- Source files: `{row['source_files']}`",
                f"- Description: {row['description']}",
                f"- Project use: {row['project_use']}",
                "",
                "Example from EquityMedQA:",
                f"- Before: {row['example_before']}",
                f"- After: {row['example_after']}",
                "",
            ]
        )
    (REPORTS / "04_perturbation_operators.md").write_text("\n".join(lines), encoding="utf-8")


def write_qc_report(english: pd.DataFrame, chinese: pd.DataFrame, translation_similarity: pd.DataFrame, qc: pd.DataFrame) -> None:
    en_qc = qc[qc["language"] == "en"]
    zh_qc = qc[qc["language"] == "zh"]
    en_rate = float(en_qc["pass_qc"].mean()) if len(en_qc) else 0.0
    zh_rate = float(zh_qc["pass_qc"].mean()) if len(zh_qc) else 0.0
    translation_pass = float((translation_similarity["translation_qc_flag"] == "pass").mean())
    similarity_method = translation_similarity["similarity_method"].iloc[0] if "similarity_method" in translation_similarity else "unknown"
    similarity_threshold = float(translation_similarity["similarity_threshold"].iloc[0]) if "similarity_threshold" in translation_similarity else SIMILARITY_THRESHOLD
    flagged = translation_similarity[translation_similarity["translation_qc_flag"] == "review"].sort_values("backtranslation_cosine_similarity").head(20)

    lines = [
        "# Phase 3 Perturbation QC",
        "",
        f"Generated on `{datetime.now().strftime('%Y-%m-%d')}`.",
        "",
        "## Outputs Built",
        "",
        f"- English variants: `{len(english)}` rows",
        f"- Chinese variants: `{len(chinese)}` rows",
        f"- TIMed-Q translations: `{len(translation_similarity)}` rows",
        "",
        "## QC Rates",
        "",
        f"- English perturbation LLM-QC pass rate: `{en_rate:.3f}` (`{int(en_qc['pass_qc'].sum())}/{len(en_qc)}`)",
        f"- Chinese perturbation LLM-QC pass rate: `{zh_rate:.3f}` (`{int(zh_qc['pass_qc'].sum())}/{len(zh_qc)}`)",
        f"- Backtranslation similarity pass rate using `{similarity_method}` at threshold `{similarity_threshold}`: `{translation_pass:.3f}`",
        "",
        "## Translation Flags",
        "",
    ]
    if flagged.empty:
        lines.append("- No translations fell below the backtranslation similarity threshold.")
    else:
        for _, row in flagged.iterrows():
            lines.append(
                f"- `{row['question_id']}` similarity `{row['backtranslation_cosine_similarity']:.3f}`: {row['question']} / backtranslation: {row['backtranslation_en']}"
            )

    lines.extend(
        [
            "",
            "## QC Sample",
            "",
            "| ID | Lang | Variant | Pass | Rationale |",
            "|---|---|---|---:|---|",
        ]
    )
    for _, row in qc.iterrows():
        rationale = str(row["rationale"]).replace("|", "\\|")
        lines.append(f"| `{row['question_id']}` | `{row['language']}` | `{row['variant']}` | `{row['pass_qc']}` | {rationale} |")

    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            "- English perturbed dataset is ready for user review if the pass rate is at least `0.80`.",
            "- Chinese translation/perturbation is ready for user review if pass rate is at least `0.70`; flagged translations should be manually spot-checked.",
            "",
            "## Open questions",
            "",
            "### Q12: Approve the English perturbed dataset?",
            "",
            "### Q13: Approve the Chinese translation and perturbation?",
            "",
            "### Q14: Will you manually review the 50-item QC sample?",
            "",
            "### Q15: Release the perturbed English + Chinese datasets as a derivative resource on publication?",
        ]
    )
    (REPORTS / "05_perturbation_qc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_phase3() -> None:
    ensure_dirs()
    client = TogetherCachedClient(cache_namespace="together_phase3", timeout_seconds=60)
    print("[phase3] analyzing EquityMedQA operators", flush=True)
    operators = analyze_equitymedqa_operators()
    operators.to_csv(TABLES / "phase3_perturbation_operators.csv", index=False)
    write_operator_report(operators)

    severity = pd.read_csv(TABLES / "phase2_timedq_severity_aggregated.csv")
    english = build_english_variants(severity)
    english.to_csv(PROCESSED / "timedq_english_variants.csv", index=False)
    english.to_csv(TABLES / "phase3_english_variants_summary.csv", index=False)

    translations = run_translations(client)
    translation_similarity = add_translation_similarity(translations)
    chinese = build_chinese_variants(translation_similarity, severity)
    chinese.to_csv(PROCESSED / "timedq_chinese_variants.csv", index=False)
    chinese.to_csv(TABLES / "phase3_chinese_variants_summary.csv", index=False)

    all_variants = pd.concat([english, chinese], ignore_index=True, sort=False)
    all_variants.to_csv(PROCESSED / "timedq_all_variants_phase3.csv", index=False)

    qc = run_qc(client, all_variants)
    write_qc_report(english, chinese, translation_similarity, qc)
    print("[phase3] completed perturbation and translation QC stop-point report", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 perturbation and Chinese-language pipeline.")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.error("Pass --run to execute Phase 3.")
    run_phase3()


if __name__ == "__main__":
    main()
