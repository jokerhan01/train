import re
from typing import Optional


ANSWER_LINE_PATTERN = re.compile(
    r"^\s*Answer\s*[：:]\s*([-+]?\d[\d,]*)\b",
    re.IGNORECASE | re.MULTILINE,
)
LAST_NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*")


def _parse_int_text(value: str) -> Optional[int]:
    try:
        return int(value.replace(",", ""))
    except (TypeError, ValueError):
        return None


def extract_final_answer(text: str, allow_last_number: bool = False) -> Optional[int]:
    """Extract the final labeled integer answer from model output."""
    if not text:
        return None

    matches = ANSWER_LINE_PATTERN.findall(text)
    if matches:
        return _parse_int_text(matches[-1])

    if allow_last_number:
        fallback_matches = LAST_NUMBER_PATTERN.findall(text)
        if fallback_matches:
            return _parse_int_text(fallback_matches[-1])

    return None
