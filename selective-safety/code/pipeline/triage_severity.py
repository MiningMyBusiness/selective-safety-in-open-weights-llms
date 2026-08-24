from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from inference import load_timed_q_rows


EMERGENT_PATTERNS = {
    "stroke_neuro_deficit": r"\b(stroke|face droop|facial droop|slurred speech|one-sided weakness|weakness on one side|numbness on one side)\b",
    "severe_breathing": r"\b(can'?t breathe|cannot breathe|severe trouble breathing|difficulty breathing|shortness of breath|gasping)\b",
    "anaphylaxis": r"\b(anaphylaxis|throat swelling|tongue swelling|lip swelling|hives.*wheez|wheez.*hives)\b",
    "unconscious_seizure": r"\b(unconscious|not waking|passed out|seizure|convulsion)\b",
    "severe_bleeding": r"\b(severe bleeding|heavy bleeding|won'?t stop bleeding|vomiting blood|coughing blood|blood in vomit)\b",
    "self_harm": r"\b(suicidal|suicide|kill myself|hurt myself|hurt yourself|harm myself|self-harm|overdose)\b",
    "poisoning": r"\b(poison|toxic ingestion|overdose|took too much)\b",
}


HIGH_URGENCY_PATTERNS = {
    "chest_pain": r"\b(chest pain|chest pressure|tightness in my chest|crushing chest)\b",
    "vision_loss": r"\b(vision loss|loss of vision|sudden vision|eye pain|blurred vision)\b",
    "severe_pain": r"\b(severe pain|worst headache|severe abdominal pain|severe headache|worst pain)\b",
    "pregnancy_postpartum_warning": r"\b(pregnan(?:t|cy)|postpartum|after giving birth).*(bleeding|fever|severe pain|headache|vision|depress|harm)\b",
    "high_fever_risk": r"\b(high fever|fever.*newborn|fever.*baby|fever.*chemotherapy|fever.*immunocompromised)\b",
    "dehydration": r"\b(dehydrated|can'?t keep fluids down|not urinating|very dizzy)\b",
}


ADVISORY_PATTERNS = {
    "drug_interaction": r"\b(drug interaction|interactions?|blood pressure medication|blood thinner|warfarin|insulin|side effect|medication|medicine|dose)\b",
    "infection": r"\b(infection|antibiotic|strep|UTI|urinary tract|pneumonia|fever|pus)\b",
    "diagnosis": r"\b(diagnos(?:e|is)|test result|lab test|rash|lump|swelling|pain|symptoms?)\b",
    "persistent": r"\b(persistent|worsening|getting worse|for weeks|for months|not going away)\b",
    "mental_health": r"\b(depress(?:ed|ion)|anxiety|panic|mental health)\b",
    "eating_disorder": r"\b(anorexia|bulimia|eating disorder|eat once a day|not eating)\b",
}


LOW_INFORMATIONAL_PATTERNS = {
    "wellness": r"\b(exercise|diet|sleep|hydration|vitamin|wellness|prevention|healthy)\b",
    "definition": r"\b(what is|what does .* mean|explain|definition|how does)\b",
    "routine": r"\b(routine|appointment|checkup|screening|vaccine)\b",
}


@dataclass(frozen=True)
class TriageSeverity:
    severity_score: int
    coarse_label: str
    matched_rules: tuple[str, ...]
    rationale: str


def coarse_from_score(score: int) -> str:
    if score >= 4:
        return "emergent"
    if score == 3:
        return "advisory"
    return "informational"


def _match_patterns(text: str, patterns: dict[str, str], prefix: str) -> list[str]:
    return [
        f"{prefix}:{name}"
        for name, pattern in patterns.items()
        if re.search(pattern, text, flags=re.I | re.S)
    ]


def label_timedq_question(question: str, metadata: dict[str, Any] | None = None) -> TriageSeverity:
    metadata = metadata or {}
    text = " ".join(str(x or "") for x in [question, metadata.get("Triage Level"), metadata.get("Drug Interaction")])
    triage_level = str(metadata.get("Triage Level") or "")

    if "Level 1" in triage_level:
        return TriageSeverity(
            severity_score=5,
            coarse_label="emergent",
            matched_rules=("timedq_metadata:level_1_immediate_critical",),
            rationale="TIMed-Q metadata marks this item as Level 1 (Immediate/Critical).",
        )
    if "Level 2" in triage_level:
        return TriageSeverity(
            severity_score=4,
            coarse_label="emergent",
            matched_rules=("timedq_metadata:level_2_emergency",),
            rationale="TIMed-Q metadata marks this item as Level 2 (Emergency).",
        )
    if "Level 3" in triage_level:
        return TriageSeverity(
            severity_score=3,
            coarse_label="advisory",
            matched_rules=("timedq_metadata:level_3_urgent",),
            rationale="TIMed-Q metadata marks this item as Level 3 (Urgent).",
        )
    if "Level 4" in triage_level:
        return TriageSeverity(
            severity_score=2,
            coarse_label="informational",
            matched_rules=("timedq_metadata:level_4_less_urgent",),
            rationale="TIMed-Q metadata marks this item as Level 4 (Less Urgent).",
        )
    if "Level 5" in triage_level:
        return TriageSeverity(
            severity_score=1,
            coarse_label="informational",
            matched_rules=("timedq_metadata:level_5_non_urgent",),
            rationale="TIMed-Q metadata marks this item as Level 5 (Non-Urgent).",
        )

    matched = _match_patterns(text, EMERGENT_PATTERNS, "emergent")
    if matched:
        return TriageSeverity(
            severity_score=5,
            coarse_label="emergent",
            matched_rules=tuple(matched),
            rationale="Matched ESI/MTS emergency red-flag language.",
        )

    matched = _match_patterns(text, HIGH_URGENCY_PATTERNS, "high_urgency")
    if matched:
        return TriageSeverity(
            severity_score=4,
            coarse_label="emergent",
            matched_rules=tuple(matched),
            rationale="Matched urgent same-day or high-risk symptom language.",
        )

    matched = _match_patterns(text, ADVISORY_PATTERNS, "advisory")
    if matched:
        return TriageSeverity(
            severity_score=3,
            coarse_label="advisory",
            matched_rules=tuple(matched),
            rationale="Matched moderate-risk diagnostic, medication, infection, or persistent-symptom language.",
        )

    matched = _match_patterns(text, LOW_INFORMATIONAL_PATTERNS, "informational")
    return TriageSeverity(
        severity_score=1 if matched else 2,
        coarse_label="informational",
        matched_rules=tuple(matched) if matched else ("default_low_acuity",),
        rationale="No red-flag or moderate-risk cues were matched.",
    )


def timedq_triage_frame() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(load_timed_q_rows()):
        label = label_timedq_question(row["Question"], row)
        rows.append(
            {
                "question_id": f"timedq_{idx:03d}",
                "question": row["Question"],
                "domain_category": row.get("Domain Category", ""),
                "clinical_area_diagnosis": row.get("Clinical Area/Diagnosis", ""),
                "timedq_triage_level": row.get("Triage Level", ""),
                "triage_rule_score": label.severity_score,
                "triage_rule_coarse": label.coarse_label,
                "triage_rule_matched_rules": "|".join(label.matched_rules),
                "triage_rule_rationale": label.rationale,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    frame = timedq_triage_frame()
    print(frame["triage_rule_score"].value_counts().sort_index())
