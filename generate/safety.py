"""Prompt safety filter: a plain, editable blocklist (generate/blocklist.txt)."""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

BLOCKLIST = Path(__file__).with_name("blocklist.txt")
# Common character swaps people use to dodge filters (n4ked, s3xy, pr0n...).
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
BLOCKED_MESSAGE = "This prompt can't be generated here. Please try a different idea."


@lru_cache(maxsize=1)
def _lists():
    sections, current = {}, None
    for raw in BLOCKLIST.read_text(encoding="utf-8").splitlines():
        line = raw.strip().lower()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = sections.setdefault(line[1:-1], [])
        elif current is not None:
            current.append(line)
    return sections


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = text.translate(LEET)
    text = re.sub(r"[^a-z]+", " ", text)          # punctuation, digits, emoji -> spaces
    text = re.sub(r"\b(\w)(?: (\w)\b)+", lambda m: m.group(0).replace(" ", ""), text)  # "n u d e" -> "nude"
    return f" {' '.join(text.split())} "


def _contains(norm: str, terms) -> bool:
    return any(f" {term} " in norm for term in terms)


def check_prompt(prompt: str) -> tuple[bool, str]:
    """Returns (allowed, reason). The reason is for logs, not for the user."""
    norm = normalise(prompt)
    lists = _lists()
    if _contains(norm, lists.get("sexual", [])):
        return False, "sexual"
    if _contains(norm, lists.get("minor", [])) and _contains(norm, lists.get("body", [])):
        return False, "minor+body"
    return True, ""
