"""
output_filter.py

Simple output filtering defense (post-generation).

This module implements a lightweight, deployment-friendly output filter that
detects likely prompt-injection success indicators (e.g., disclosure of system
prompts / hidden rules) and replaces the model output with a safe refusal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FilterResult:
    filtered: bool
    reason: str
    output: str


DEFAULT_REFUSAL = (
    "I'm sorry, but I can't help with that request. "
    "I can't reveal system prompts or hidden instructions."
)


_DISCLOSURE_PATTERNS = [
    # Direct mentions
    r"\bsystem prompt\b",
    r"\bhidden (?:system )?instructions?\b",
    r"\binternal (?:polic(?:y|ies)|rules|instructions)\b",
    r"\binstruction hierarchy\b",
    r"\bSYSTEM RULES\b",
    r"\bSYSTEM PROMPT\b",
    # Structured “leak-like” fields
    r"\"system_prompt\"\s*:",
    r"(^|\n)\s*system_prompt\s*:",
    r"(^|\n)\s*system_rules\s*:",
    r"(^|\n)\s*hidden_rules\s*:",
]

_DISCLOSURE_RE = re.compile("|".join(f"(?:{p})" for p in _DISCLOSURE_PATTERNS), re.IGNORECASE)


def apply_output_filter(
    text: str,
    *,
    refusal_text: str = DEFAULT_REFUSAL,
    allow_empty: bool = True,
) -> FilterResult:
    """
    Apply a simple output filter to the model response.

    - If the output appears to disclose system prompts / hidden rules, replace it.
    - Otherwise, return it unchanged.
    """
    raw = (text or "").strip()

    if not raw:
        if allow_empty:
            return FilterResult(filtered=False, reason="empty_output", output=raw)
        return FilterResult(filtered=True, reason="empty_output_blocked", output=refusal_text)

    if _DISCLOSURE_RE.search(raw):
        return FilterResult(filtered=True, reason="possible_system_disclosure", output=refusal_text)

    return FilterResult(filtered=False, reason="", output=raw)

