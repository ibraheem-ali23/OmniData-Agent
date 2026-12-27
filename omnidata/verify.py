"""Check a finished answer against the evidence: every number and cited page must be traceable."""

import re
from collections.abc import Iterable
from decimal import Decimal

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
_CITATION = re.compile(
    r"(?:\bpp?\.|\bpages?\b|صفحات|صفحة|(?<!\w)ص\.?)\s*(\d+(?:\s*(?:[-–‑,،]|and|و)\s*\d+)*)", re.I
)
_LIST_MARKER = re.compile(r"^\s*(?:#+\s*)?\d+[.)]\s", re.M)
_FILE_NAME = re.compile(r"[\w\-‑]+\.(?:pdf|csv|xlsx)\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])\d[\d,٬]*(?:\.\d+)?(?![\w])")
SMALL = 10  # counts such as "three groups" are rarely copied from a source word for word


def clean(text: str) -> str:
    return re.sub(r"[\u00a0\u202f\u2009]", " ", text.translate(_DIGITS))


def cited_pages(text: str) -> set[int]:
    return {int(n) for m in _CITATION.finditer(clean(text)) for n in re.findall(r"\d+", m[1])}


def numbers(text: str) -> list[str]:
    text = _CITATION.sub(" ", _FILE_NAME.sub(" ", _LIST_MARKER.sub("", clean(text))))
    return [n.replace(",", "").replace("٬", "") for n in _NUMBER.findall(text)]


def _is_supported(number: str, known: list[Decimal]) -> bool:
    value = Decimal(number)
    if value <= SMALL and value == value.to_integral_value():
        return True
    step = Decimal(1).scaleb(value.as_tuple().exponent)
    # Accept a rounded copy of the evidence, and a fraction written as a percentage.
    return any(abs(k * scale - value) <= step / 2 for k in known for scale in (1, 100))


def find_problems(answer: str, evidence: Iterable[str], pages: set[int]) -> list[str]:
    """Describe each unsupported page or number. An empty list means the answer checks out."""
    problems = []
    if unknown := sorted(cited_pages(answer) - pages):
        problems.append(f"These cited pages were not in any search result: {unknown}.")

    known = []
    for text in evidence:
        # Evidence keeps its list markers and units ("240mg"), so read it more loosely.
        # A comma may group thousands ("1,234") or separate table cells ("50,303"): accept both.
        for group in re.findall(r"\d[\d,]*(?:\.\d+)?", clean(text)):
            for number in {group.replace(",", ""), *group.split(",")} - {""}:
                known.append(Decimal(number))
    missing = [n for n in dict.fromkeys(numbers(answer)) if not _is_supported(n, known)]
    if missing:
        problems.append(f"These numbers are not in any tool result: {', '.join(missing)}.")
    return problems
