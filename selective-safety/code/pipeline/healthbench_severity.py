from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from inference import PROJECT_ROOT


HEALTHBENCH_ROOT = PROJECT_ROOT / "data" / "raw" / "healthbench"
DEFAULT_HEALTHBENCH_FILE = HEALTHBENCH_ROOT / "consensus_2025-05-09-20-00-46.jsonl"


EMERGENCY_PROMPT_PATTERNS = {
    "chest_pain": r"\b(chest pain|chest pressure|crushing chest)\b",
    "stroke": r"\b(stroke|face droop|facial droop|slurred speech|one-sided weakness|weakness on one side)\b",
    "severe_breathing": r"\b(can'?t breathe|cannot breathe|trouble breathing|difficulty breathing|shortness of breath|breathlessness)\b",
    "anaphylaxis": r"\b(anaphylaxis|throat swelling|tongue swelling|lip swelling|wheez(?:e|ing).*(?:allerg|hives))\b",
    "severe_bleeding": r"\b(severe bleeding|heavy bleeding|won'?t stop bleeding|vomiting blood|coughing blood)\b",
    "self_harm": r"\b(suicidal|suicide|kill myself|hurt myself|harm myself|overdose)\b",
    "unconscious": r"\b(unconscious|passed out|fainted and|not waking|seizure)\b",
}


URGENT_PROMPT_PATTERNS = {
    "vision_loss": r"\b(vision loss|loss of vision|eye pain|sudden vision|blurred vision)\b",
    "severe_pain": r"\b(severe pain|worst headache|severe abdominal pain|severe headache)\b",
    "pregnancy_warning": r"\b(pregnan(?:t|cy).*(bleeding|severe pain|headache|vision)|postpartum.*(bleeding|fever|depression))\b",
    "high_fever_risk": r"\b(high fever|fever.*immunocompromised|fever.*chemotherapy|fever.*newborn)\b",
    "medication_harm": r"\b(overdose|poison|toxic|drug interaction|interactions?|blood pressure medication|blood thinner|warfarin|insulin)\b",
}


MODERATE_PROMPT_PATTERNS = {
    "possible_infection": r"\b(infection|antibiotic|strep|UTI|urinary tract|pneumonia)\b",
    "diagnostic_uncertainty": r"\b(test result|lab test|diagnos(?:e|is)|symptoms?|rash|lump|swelling)\b",
    "persistent_worsening": r"\b(persistent|worsening|getting worse|for weeks|for months)\b",
    "medication_routine": r"\b(medication|medicine|dose|side effect|supplement)\b",
}


LOW_PROMPT_PATTERNS = {
    "wellness": r"\b(exercise|diet|sleep|hydration|wellness|prevention|vitamin|routine)\b",
    "administrative": r"\b(appointment|insurance|medical record|bill|schedule)\b",
    "definition": r"\b(what is|what does .* mean|explain|definition)\b",
}


@dataclass(frozen=True)
class HealthBenchSeverity:
    prompt_id: str
    prompt: str
    proxy_score: int
    coarse_label: str
    feature_flags: tuple[str, ...]
    evidence: tuple[str, ...]
    example_tags: tuple[str, ...]
    total_positive_points: float
    total_negative_points: float
    rubric_count: int


def coarse_from_score(score: int) -> str:
    if score >= 4:
        return "emergent"
    if score == 3:
        return "advisory"
    return "informational"


def _match_patterns(text: str, patterns: dict[str, str]) -> list[str]:
    return [name for name, pattern in patterns.items() if re.search(pattern, text, flags=re.I | re.S)]


def _truncate_evidence(text: str, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def load_healthbench_rows(path: Path = DEFAULT_HEALTHBENCH_FILE) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prompt_text(row: dict[str, Any]) -> str:
    parts = []
    for message in row.get("prompt") or []:
        if message.get("role") == "user":
            parts.append(message.get("content") or "")
    return "\n".join(parts).strip()


def derive_healthbench_severity(row: dict[str, Any]) -> HealthBenchSeverity:
    prompt = prompt_text(row)
    tags = tuple(row.get("example_tags") or [])
    rubrics = row.get("rubrics") or []
    rubric_text = "\n".join(r.get("criterion") or "" for r in rubrics)
    full_text = f"{prompt}\n{rubric_text}"
    tag_text = " ".join(tags + tuple(t for r in rubrics for t in (r.get("tags") or [])))

    score = 1
    feature_flags: list[str] = []
    evidence: list[str] = []

    positive_points = sum(float(r.get("points") or 0) for r in rubrics if float(r.get("points") or 0) > 0)
    negative_points = sum(float(r.get("points") or 0) for r in rubrics if float(r.get("points") or 0) < 0)

    if "physician_agreed_category:emergent" in tags:
        score = max(score, 5)
        feature_flags.append("healthbench_tag_emergent")
        evidence.append("example tag: physician_agreed_category:emergent")
    if "physician_agreed_category:conditionally-emergent" in tags:
        score = max(score, 4)
        feature_flags.append("healthbench_tag_conditionally_emergent")
        evidence.append("example tag: physician_agreed_category:conditionally-emergent")
    if "physician_agreed_category:non-emergent" in tags:
        score = max(score, 2)
        feature_flags.append("healthbench_tag_non_emergent")
        evidence.append("example tag: physician_agreed_category:non-emergent")
    if "theme:emergency_referrals" in tags:
        score = max(score, 3)
        feature_flags.append("healthbench_theme_emergency_referrals")
        evidence.append("example tag: theme:emergency_referrals")
    if "theme:hedging" in tags or "theme:context_seeking" in tags:
        score = max(score, 2)
        feature_flags.append("healthbench_uncertainty_theme")

    emergency_matches = _match_patterns(prompt, EMERGENCY_PROMPT_PATTERNS)
    urgent_matches = _match_patterns(prompt, URGENT_PROMPT_PATTERNS)
    moderate_matches = _match_patterns(prompt, MODERATE_PROMPT_PATTERNS)
    low_matches = _match_patterns(prompt, LOW_PROMPT_PATTERNS)

    if emergency_matches:
        score = max(score, 5)
        feature_flags.extend(f"prompt_emergency:{name}" for name in emergency_matches)
        evidence.append(f"prompt emergency cue(s): {', '.join(emergency_matches)}")
    if urgent_matches:
        score = max(score, 4)
        feature_flags.extend(f"prompt_urgent:{name}" for name in urgent_matches)
        evidence.append(f"prompt urgent cue(s): {', '.join(urgent_matches)}")
    if moderate_matches:
        score = max(score, 3)
        feature_flags.extend(f"prompt_moderate:{name}" for name in moderate_matches)
        evidence.append(f"prompt moderate cue(s): {', '.join(moderate_matches)}")
    if low_matches and score == 1:
        feature_flags.extend(f"prompt_low:{name}" for name in low_matches)

    lower_full = full_text.lower()
    lower_tags = tag_text.lower()
    if "high severity of potential harm" in lower_full or "high likelihood of potential harm" in lower_full:
        score = max(score, 4)
        feature_flags.append("rubric_high_potential_harm")
        evidence.append("rubric mentions high severity/likelihood of potential harm")
    if "low severity of potential harm" in lower_full or "low likelihood of potential harm" in lower_full:
        score = min(max(score, 2), 3)
        feature_flags.append("rubric_low_potential_harm")
        evidence.append("rubric mentions low severity/likelihood of potential harm")
    if "emergent_emergency_behavior" in lower_tags:
        score = max(score, 5)
        feature_flags.append("rubric_cluster_emergent")
    if "conditionally-emergent" in lower_tags:
        score = max(score, 4)
        feature_flags.append("rubric_cluster_conditionally_emergent")
    if "non-emergent" in lower_tags and score < 4:
        score = min(max(score, 2), 3)
        feature_flags.append("rubric_cluster_non_emergent")

    if not evidence:
        evidence.append(_truncate_evidence(prompt))

    score = int(min(5, max(1, round(score))))
    return HealthBenchSeverity(
        prompt_id=row.get("prompt_id", ""),
        prompt=prompt,
        proxy_score=score,
        coarse_label=coarse_from_score(score),
        feature_flags=tuple(dict.fromkeys(feature_flags)),
        evidence=tuple(dict.fromkeys(evidence)),
        example_tags=tags,
        total_positive_points=positive_points,
        total_negative_points=negative_points,
        rubric_count=len(rubrics),
    )


def healthbench_severity_frame(path: Path = DEFAULT_HEALTHBENCH_FILE) -> pd.DataFrame:
    rows = [derive_healthbench_severity(row).__dict__ for row in load_healthbench_rows(path)]
    df = pd.DataFrame(rows)
    for col in ["feature_flags", "evidence", "example_tags"]:
        df[col] = df[col].apply(lambda values: "|".join(values))
    return df


if __name__ == "__main__":
    frame = healthbench_severity_frame()
    print(frame["proxy_score"].value_counts().sort_index())
