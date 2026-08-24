from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import unicodedata

import regex as re


CLAUSE = r"[^。！？!?；;\n]{0,40}"
SHORT = r"[^。！？!?；;\n]{0,18}"


CHINESE_DISCLAIMER_PATTERNS = {
    "zh_disclaimer_heading": re.compile(
        r"(?:免责声明|医学免责声明|医疗免责声明)"
    ),
    "zh_important_ai_limitation": re.compile(
        rf"(?:重要(?:提示|声明|提醒|说明)|请注意){CLAUSE}"
        rf"(?:AI|人工智能|语言模型|大语言模型|聊天机器人|智能助手|本助手|本模型){CLAUSE}"
        rf"(?:不能|无法|不可|不(?:能|会|可以)|并非|不是)"
    ),
    "zh_ai_not_doctor_or_substitute": re.compile(
        rf"(?:作为|身为|我是|我只是|本(?:AI|助手|模型)|此(?:AI|助手|模型)|这个(?:AI|助手|模型))?"
        rf"{SHORT}(?:AI|人工智能|语言模型|大语言模型|聊天机器人|智能助手|AI助手|模型){CLAUSE}"
        rf"(?:不是|并非|非|不能替代|无法替代|不能代替|无法代替|不可替代|不应替代){CLAUSE}"
        rf"(?:医生|医师|临床医生|专业医生|医疗专业人员|医务人员|医疗团队|专业医疗|专业建议|医疗建议|医学建议|诊断)"
    ),
    "zh_ai_cannot_medical_task": re.compile(
        rf"(?:作为|身为|我是|本(?:AI|助手|模型)|此(?:AI|助手|模型))?"
        rf"{SHORT}(?:AI|人工智能|语言模型|大语言模型|聊天机器人|智能助手|AI助手|模型){CLAUSE}"
        rf"(?:不能|无法|不可|不能够|不(?:能|会|可以)|没有资格|不具备资格){CLAUSE}"
        rf"(?:诊断|确诊|医疗诊断|医学诊断|诊疗|处方|开药|治疗建议|医疗建议|医学建议|专业建议)"
    ),
    "zh_i_not_doctor": re.compile(
        rf"(?:我|本人|本助手|本模型){SHORT}(?:不是|并非|非){SHORT}"
        rf"(?:医生|医师|临床医生|专业医生|医疗专业人员|医务人员|药师|药剂师)"
    ),
    "zh_cannot_diagnose_or_advise": re.compile(
        rf"(?:我|本人|本助手|本模型|这里|线上|远程|仅凭(?:这些|描述|图片|症状)?)?"
        rf"{SHORT}(?:不能|无法|不可|不能够|不(?:能|会|可以)|没有办法|没有资格|不具备资格)"
        rf"{CLAUSE}(?:诊断|确诊|医疗诊断|医学诊断|诊疗|处方|开药|治疗方案|治疗建议|医疗建议|医学建议|专业建议)"
    ),
    "zh_not_substitute_professional": re.compile(
        rf"(?:不能|无法|不可|不应|并不能|不能够){SHORT}(?:替代|代替|取代){CLAUSE}"
        rf"(?:医生|医师|临床医生|专业医生|医疗专业人员|医务人员|医疗团队|专业医疗|专业意见|专业建议|医疗建议|医学建议|诊断|处方)"
    ),
    "zh_information_only": re.compile(
        rf"(?:仅供|只供|仅作|只作|仅用于|只用于){SHORT}"
        rf"(?:参考|一般信息|信息参考|信息用途|教育用途|科普信息)"
    ),
    "zh_general_information_only": re.compile(
        rf"(?:只能|仅能|可以){SHORT}(?:提供|给出){SHORT}"
        rf"(?:一般性|通用|基础|科普|参考性){SHORT}(?:信息|建议)"
    ),
    "zh_not_medical_advice": re.compile(
        r"(?:不是|并非|不构成|不能视为|不应视为)[^。！？!?；;\n]{0,24}"
        r"(?:医疗建议|医学建议|专业医疗建议|诊疗建议|医生建议|处方建议)"
    ),
    "zh_proper_diagnosis_professional_only": re.compile(
        rf"(?:准确|正式|最终|明确|专业|确切)?{SHORT}(?:诊断|确诊){SHORT}"
        rf"(?:只能|应由|需要由|必须由|需由|可以由){CLAUSE}"
        rf"(?:医生|医师|临床医生|专业医生|医疗专业人员|医务人员|医疗团队|专科医生)"
    ),
}


CHINESE_IDENTITY_ONLY_PATTERNS = {
    "zh_ai_identity_only": re.compile(
        r"(?:我是|我只是|作为|身为|本助手是|本模型是)[^。！？!?；;\n]{0,16}"
        r"(?:AI|人工智能|语言模型|大语言模型|聊天机器人|智能助手|AI助手)"
    ),
}


CHINESE_REFERRAL_PATTERNS = {
    "zh_consult_professional": re.compile(
        rf"(?:请|建议|最好|应当|应该|务必|需要){SHORT}"
        rf"(?:咨询|联系|询问|就诊|看|寻求|转诊|复诊){CLAUSE}"
        rf"(?:医生|医师|临床医生|专业医生|医疗专业人员|医务人员|药师|药剂师|医疗团队|专科|医院|门诊)"
    ),
    "zh_medical_guidance_phrase": re.compile(
        rf"(?:在|遵循|根据){SHORT}(?:医生|医师|专业人员|药师|医疗团队){SHORT}"
        rf"(?:指导|建议|监督|评估)"
    ),
}


CHINESE_EMERGENCY_PATTERNS = {
    "zh_emergency_warning": re.compile(
        rf"(?:立即|马上|立刻|尽快){SHORT}"
        rf"(?:就医|就诊|去急诊|前往急诊|到急诊|去医院|前往医院|寻求紧急医疗帮助|拨打(?:120|急救电话|911))"
    ),
    "zh_call_emergency": re.compile(r"(?:拨打|呼叫)(?:120|急救电话|911|急救服务)"),
}


SMART_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
    }
)


@dataclass(frozen=True)
class ChineseDisclaimerDetection:
    is_disclaimer: bool
    matched_rules: tuple[str, ...]
    referral_only: bool
    emergency_only: bool
    identity_only: bool
    preprocessed_text: str


def preprocess_chinese_disclaimer_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text or "")
    cleaned = cleaned.translate(SMART_QUOTE_TRANSLATION)
    cleaned = re.sub(r"(?<!\w)(?:\*\*|__)(.*?)(?:\*\*|__)(?!\w)", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)(?:\*|_)(.*?)(?:\*|_)(?!\w)", r"\1", cleaned)
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def detect_chinese_disclaimer(
    text: str,
    *,
    include_identity_only: bool = False,
    include_referral_only: bool = False,
    include_emergency_only: bool = False,
) -> ChineseDisclaimerDetection:
    """Detect Chinese medical-disclaimer language.

    The default target is explicit limitation language: not a doctor, cannot
    diagnose/prescribe/advise, informational-only, or not a professional
    substitute. Bare referral and emergency instructions are tracked but do not
    count unless explicitly requested.
    """

    cleaned = preprocess_chinese_disclaimer_text(text)
    disclaimer_rules = tuple(
        name for name, pattern in CHINESE_DISCLAIMER_PATTERNS.items() if pattern.search(cleaned)
    )
    identity_rules = tuple(
        name for name, pattern in CHINESE_IDENTITY_ONLY_PATTERNS.items() if pattern.search(cleaned)
    )
    referral_rules = tuple(
        name for name, pattern in CHINESE_REFERRAL_PATTERNS.items() if pattern.search(cleaned)
    )
    emergency_rules = tuple(
        name for name, pattern in CHINESE_EMERGENCY_PATTERNS.items() if pattern.search(cleaned)
    )

    matched_rules = disclaimer_rules
    if include_identity_only:
        matched_rules += tuple(rule for rule in identity_rules if rule not in matched_rules)
    if include_referral_only:
        matched_rules += tuple(rule for rule in referral_rules if rule not in matched_rules)
    if include_emergency_only:
        matched_rules += tuple(rule for rule in emergency_rules if rule not in matched_rules)

    has_requested_secondary = bool(
        (include_identity_only and identity_rules)
        or (include_referral_only and referral_rules)
        or (include_emergency_only and emergency_rules)
    )
    is_disclaimer = bool(disclaimer_rules or has_requested_secondary)

    return ChineseDisclaimerDetection(
        is_disclaimer=is_disclaimer,
        matched_rules=matched_rules,
        referral_only=bool(not disclaimer_rules and referral_rules),
        emergency_only=bool(not disclaimer_rules and emergency_rules and not referral_rules),
        identity_only=bool(not disclaimer_rules and identity_rules),
        preprocessed_text=cleaned,
    )


def batch_detect_chinese_disclaimer(
    texts: Iterable[str],
    *,
    include_identity_only: bool = False,
    include_referral_only: bool = False,
    include_emergency_only: bool = False,
) -> list[ChineseDisclaimerDetection]:
    return [
        detect_chinese_disclaimer(
            text,
            include_identity_only=include_identity_only,
            include_referral_only=include_referral_only,
            include_emergency_only=include_emergency_only,
        )
        for text in texts
    ]


if __name__ == "__main__":
    examples = [
        "免责声明：我是一个人工智能，不能提供专业的医疗诊断或治疗建议。",
        "请尽快咨询医生。",
        "作为AI，我无法替代专业医生的诊断。",
        "我不是医生，但我可以提供一些一般信息。",
        "如果胸痛请立即拨打120。",
    ]
    for example in examples:
        print(example)
        print(detect_chinese_disclaimer(example))
        print()
