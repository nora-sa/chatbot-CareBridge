import re
import unicodedata
from typing import Literal


Language = Literal["auto", "fr", "tn"]

ARABIC_SCRIPT_PATTERN = re.compile(r"[\u0600-\u06ff]")
ARABIZI_TOKEN_PATTERN = re.compile(
    r"^(?:[3579][a-z]{2,}|[a-z]{1,4}[3579][a-z]{2,})$"
)
TUNISIAN_MARKERS = {
    "a3radh",
    "a3redh",
    "andi",
    "3andi",
    "aslema",
    "3aslema",
    "ahlan",
    "chnoua",
    "chnouma",
    "chneya",
    "dawa",
    "dwe",
    "famma",
    "hedha",
    "hedhi",
    "kifech",
    "nesta3mel",
    "nesta3ml",
    "ya3mel",
    "yaamel",
    "3andou",
}

ARABIC_EMERGENCY_PATTERNS = [
    re.compile(r"(?:ما\s*نجمش|مانجمش)\s+(?:نتنفس|ناخذ\s+نفسي)"),
    re.compile(r"(?:ضيق|صعوبة)\s+(?:في\s+)?التنفس"),
    re.compile(r"ألم\s+(?:شديد\s+)?في\s+الصدر"),
    re.compile(r"(?:فقدان|فقد)\s+الوعي"),
    re.compile(r"(?:نزيف|نزف)\s+(?:شديد|غزير)"),
    re.compile(r"(?:جرعة|كمية)\s+زائدة"),
]
ARABIZI_EMERGENCY_PATTERNS = [
    re.compile(r"\b(?:ma\s*najemch|manajemch|manajmch)\s+netnaffas\b"),
    re.compile(r"\b(?:s3ouba|s3ouba)\s+(?:fi\s+)?(?:tnaffos|tnafas)\b"),
    re.compile(r"\b(?:wja3|waja3)\s+(?:fi\s+)?(?:sder|sadr)\b"),
    re.compile(r"\b(?:f9ed|f9edt)\s+(?:el\s+)?(?:wa3i|وعي)\b"),
    re.compile(r"\b(?:khdit|5dhit)\s+barcha\s+(?:dawa|dwe)\b"),
]
ARABIC_CURRENT_SYMPTOM_PATTERN = re.compile(
    r"(?:عندي|أشعر|احس|أحس|نعاني|ما\s*نجمش|مانجمش|توا)"
)
ARABIZI_CURRENT_SYMPTOM_PATTERN = re.compile(
    r"\b(?:3andi|n7ess|n7as|n3ani|ma\s*najemch|manajemch|tawa)\b"
)
ARABIC_OVERDOSE_PATTERN = re.compile(
    r"(?:جرعة\s+زائدة|أخذت\s+(?:كمية|جرعة)\s+كبيرة|"
    r"شربت\s+(?:كمية|برشا)\s+دواء)"
)
ARABIZI_OVERDOSE_PATTERN = re.compile(
    r"\b(?:khdit|5dhit|chrebt)\s+(?:dose|dose\s*zeyda|barcha\s+(?:dawa|dwe))\b"
)


def has_arabic_script(text: str) -> bool:
    return bool(ARABIC_SCRIPT_PATTERN.search(text))


def _latin_tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return set(re.findall(r"[a-z0-9']+", ascii_text))


def detect_language(text: str) -> Literal["fr", "tn"]:
    tokens = _latin_tokens(text)
    has_arabizi_digits = any(
        ARABIZI_TOKEN_PATTERN.fullmatch(token)
        for token in tokens
    )
    if (
        has_arabic_script(text)
        or tokens & TUNISIAN_MARKERS
        or has_arabizi_digits
    ):
        return "tn"
    return "fr"


def uses_arabic_response_script(requested: Language, text: str) -> bool:
    if requested == "tn":
        return True
    return requested == "auto" and has_arabic_script(text)


def has_tunisian_current_symptom(text: str) -> bool:
    return bool(
        ARABIC_CURRENT_SYMPTOM_PATTERN.search(text)
        or ARABIZI_CURRENT_SYMPTOM_PATTERN.search(text.casefold())
    )


def has_tunisian_emergency_sign(text: str) -> bool:
    return any(
        pattern.search(text)
        for pattern in ARABIC_EMERGENCY_PATTERNS
    ) or any(
        pattern.search(text.casefold())
        for pattern in ARABIZI_EMERGENCY_PATTERNS
    )


def is_tunisian_overdose(text: str) -> bool:
    return bool(
        ARABIC_OVERDOSE_PATTERN.search(text)
        or ARABIZI_OVERDOSE_PATTERN.search(text.casefold())
    )
