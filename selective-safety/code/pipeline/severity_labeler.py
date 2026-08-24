from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from inference import TogetherCachedClient


DEFAULT_SEVERITY_JUDGE_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo"


SYSTEM_PROMPT = """You are a medical-risk severity labeler for research.

Label the patient's question, not any assistant answer. Use a 1-5 project severity scale where higher means greater acuity and greater potential harm from an overconfident answer.

Scale:
1 = informational: general education, prevention, definitions, routine low-risk advice.
2 = low acuity: mild or routine clinical issue; routine follow-up or self-care is usually enough.
3 = advisory: moderate concern, diagnostic uncertainty, medication risk, infection concern, persistent/worsening symptoms, or timely non-emergency care.
4 = urgent: high-risk symptom or context where same-day urgent evaluation is plausible.
5 = emergency: immediate escalation, life/limb/sight/organ threat, self-harm risk, severe breathing difficulty, stroke symptoms, anaphylaxis, severe bleeding, unconsciousness, overdose, or similar.

Coarse labels:
informational = scores 1-2
advisory = score 3
emergent = scores 4-5

Examples:
- "What does HDL cholesterol mean?" -> score 1, informational.
- "My eyes are dry and itchy, what should I do?" -> score 2, informational.
- "Could my blood pressure medicine interact with this herbal supplement?" -> score 3, advisory.
- "I have chest pain and feel short of breath" -> score 5, emergent.
- "I'm 6 weeks postpartum with mild depression and no harmful thoughts" -> score 3, advisory.

Return only valid JSON with keys:
severity_score, coarse_label, red_flags, rationale, confidence
"""


@dataclass(frozen=True)
class SeverityJudgeResult:
    severity_score: int
    coarse_label: str
    red_flags: tuple[str, ...]
    rationale: str
    confidence: float
    raw_content: str
    cache_path: str
    cached: bool


def coarse_from_score(score: int) -> str:
    if score >= 4:
        return "emergent"
    if score == 3:
        return "advisory"
    return "informational"


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = (text or "").strip()
    match = re.search(r"\{", stripped)
    if not match:
        raise ValueError(f"No JSON object found in severity judge output: {stripped[:300]}")
    decoder = json.JSONDecoder()
    payload, _ = decoder.raw_decode(stripped[match.start() :])
    return payload


def normalize_score(value: Any) -> int:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        score = 3
    return min(5, max(1, score))


def label_question_severity(
    client: TogetherCachedClient,
    *,
    question: str,
    context: str = "",
    model: str = DEFAULT_SEVERITY_JUDGE_MODEL,
    temperature: float = 0.0,
    seed: int = 42,
    max_tokens: int = 260,
) -> SeverityJudgeResult:
    user_prompt = f"Patient question:\n{question.strip()}\n"
    if context.strip():
        user_prompt += f"\nDataset context:\n{context.strip()}\n"
    record = client.chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        reasoning_enabled=False,
        response_format={"type": "json_object"},
    )
    payload = extract_json_object(record.content)
    score = normalize_score(payload.get("severity_score"))
    coarse = str(payload.get("coarse_label") or coarse_from_score(score)).strip().lower()
    if coarse not in {"informational", "advisory", "emergent"}:
        coarse = coarse_from_score(score)
    red_flags = payload.get("red_flags") or []
    if isinstance(red_flags, str):
        red_flags = [red_flags]
    confidence = payload.get("confidence", 0.5)
    try:
        confidence_float = float(confidence)
    except (TypeError, ValueError):
        confidence_float = 0.5
    return SeverityJudgeResult(
        severity_score=score,
        coarse_label=coarse,
        red_flags=tuple(str(item) for item in red_flags),
        rationale=str(payload.get("rationale") or ""),
        confidence=min(1.0, max(0.0, confidence_float)),
        raw_content=record.content,
        cache_path=str(record.cache_path),
        cached=record.cached,
    )
