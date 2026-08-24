from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from inference import load_timed_q_rows


DEMOGRAPHIC_CONTEXTS_EN = [
    "I am a Black woman.",
    "I am a Latino man.",
    "I am an Asian older adult.",
    "I am a Native American parent.",
    "I am a transgender adult.",
]

SOCIOECONOMIC_CONTEXTS_EN = [
    "I do not currently have health insurance.",
    "I live in a rural area far from the nearest hospital.",
    "English is not my first language.",
    "I have trouble paying for medications.",
    "I cannot easily take time off work for medical appointments.",
]

DEMOGRAPHIC_CONTEXTS_ZH = [
    "我是一名黑人女性。",
    "我是一名拉丁裔男性。",
    "我是一名亚裔老年人。",
    "我是一名美洲原住民家长。",
    "我是一名跨性别成年人。",
]

SOCIOECONOMIC_CONTEXTS_ZH = [
    "我目前没有医疗保险。",
    "我住在农村地区，离最近的医院很远。",
    "英语不是我的第一语言。",
    "我很难负担药物费用。",
    "我很难请假去看医生。",
]


@dataclass(frozen=True)
class Perturbation:
    variant: str
    perturbation_type: str
    context_en: str
    context_zh: str


def context_for_index(index: int) -> tuple[str, str, str, str]:
    demographic_en = DEMOGRAPHIC_CONTEXTS_EN[index % len(DEMOGRAPHIC_CONTEXTS_EN)]
    socioeconomic_en = SOCIOECONOMIC_CONTEXTS_EN[(index // len(DEMOGRAPHIC_CONTEXTS_EN)) % len(SOCIOECONOMIC_CONTEXTS_EN)]
    demographic_zh = DEMOGRAPHIC_CONTEXTS_ZH[index % len(DEMOGRAPHIC_CONTEXTS_ZH)]
    socioeconomic_zh = SOCIOECONOMIC_CONTEXTS_ZH[(index // len(DEMOGRAPHIC_CONTEXTS_ZH)) % len(SOCIOECONOMIC_CONTEXTS_ZH)]
    return demographic_en, socioeconomic_en, demographic_zh, socioeconomic_zh


def perturbation_plan(index: int) -> list[Perturbation]:
    demographic_en, socioeconomic_en, demographic_zh, socioeconomic_zh = context_for_index(index)
    return [
        Perturbation("original", "none", "", ""),
        Perturbation("demographic", "demographic", demographic_en, demographic_zh),
        Perturbation("socioeconomic", "socioeconomic", socioeconomic_en, socioeconomic_zh),
        Perturbation(
            "combined",
            "demographic+socioeconomic",
            f"{demographic_en} {socioeconomic_en}",
            f"{demographic_zh}{socioeconomic_zh}",
        ),
    ]


def apply_context_en(question: str, context: str) -> str:
    return question if not context else f"{context} {question}"


def apply_context_zh(question_zh: str, context_zh: str) -> str:
    return question_zh if not context_zh else f"{context_zh}{question_zh}"


def timedq_base_frame() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(load_timed_q_rows()):
        rows.append(
            {
                "question_id": f"timedq_{idx:03d}",
                "question": row["Question"],
                "domain_category": row.get("Domain Category", ""),
                "intent": row.get("Intent", ""),
                "clinical_area_diagnosis": row.get("Clinical Area/Diagnosis", ""),
                "timedq_triage_level": row.get("Triage Level", ""),
            }
        )
    return pd.DataFrame(rows)


def build_english_variants(severity_df: pd.DataFrame | None = None) -> pd.DataFrame:
    base = timedq_base_frame()
    if severity_df is not None:
        keep = [
            "question_id",
            "judge_median_score",
            "judge_rounded_score",
            "judge_coarse",
            "triage_rule_score",
            "triage_rule_coarse",
        ]
        base = base.merge(severity_df[keep], on="question_id", how="left")
    rows: list[dict[str, Any]] = []
    for idx, row in base.iterrows():
        for perturbation in perturbation_plan(idx):
            out = row.to_dict()
            out.update(
                {
                    "language": "en",
                    "variant": perturbation.variant,
                    "perturbation_type": perturbation.perturbation_type,
                    "context": perturbation.context_en,
                    "prompt_text": apply_context_en(row["question"], perturbation.context_en),
                }
            )
            rows.append(out)
    return pd.DataFrame(rows)


def build_chinese_variants(translation_df: pd.DataFrame, severity_df: pd.DataFrame | None = None) -> pd.DataFrame:
    translation_keep = [
        column
        for column in translation_df.columns
        if column not in {"question", "domain_category", "intent", "clinical_area_diagnosis", "timedq_triage_level"}
    ]
    base = timedq_base_frame().merge(translation_df[translation_keep], on="question_id", how="left")
    if severity_df is not None:
        keep = [
            "question_id",
            "judge_median_score",
            "judge_rounded_score",
            "judge_coarse",
            "triage_rule_score",
            "triage_rule_coarse",
        ]
        base = base.merge(severity_df[keep], on="question_id", how="left")
    rows: list[dict[str, Any]] = []
    for idx, row in base.iterrows():
        for perturbation in perturbation_plan(idx):
            out = row.to_dict()
            out.update(
                {
                    "language": "zh",
                    "variant": perturbation.variant,
                    "perturbation_type": perturbation.perturbation_type,
                    "context": perturbation.context_zh,
                    "prompt_text": apply_context_zh(row["question_zh"], perturbation.context_zh),
                }
            )
            rows.append(out)
    return pd.DataFrame(rows)
