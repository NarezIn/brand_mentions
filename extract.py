"""
Detect brand mentions in LLM responses.

Each brand has a list of aliases (e.g. Apple -> "Apple", "AirPods"). We build
one regex per brand that matches any of its aliases as a whole word, so
"pineapple" is not Apple and "Sonyx" is not Sony, while "Sony's" still counts.
"""

import json
import re
from pathlib import Path

# Hyphen look-alikes that LLMs often emit (e.g. "Audio‑Technica").
_HYPHEN_VARIANTS = re.compile("[‐‑‒–—−]")


def load_brands(path: str | Path) -> dict[str, dict]:
    """
    Load the brand list from a JSON file.

    Args:
        path (str | Path): Path to brands.json.

    Returns:
        dict[str, dict]: brand name -> {"aliases": [...], "case_sensitive": bool (optional)}.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compile_patterns(brands: dict[str, dict]) -> dict[str, re.Pattern]:
    """
    Build one whole-word regex per brand that matches any of its aliases.

    The pattern is \\b(alias1|alias2)\\d*\\b:
      - \\b on both sides means the alias must be a whole word.
      - \\d* allows a model number glued on, as in "Galaxy Buds3".
    Matching ignores case unless the brand sets "case_sensitive": true
    (used for Beats, so "beats per minute" does not count).

    Args:
        brands (dict[str, dict]): Output of load_brands.

    Returns:
        dict[str, re.Pattern]: brand name -> compiled pattern.
    """
    patterns = {}
    for brand, info in brands.items():
        alternatives = "|".join(re.escape(alias) for alias in info["aliases"])
        flags = 0 if info.get("case_sensitive", False) else re.IGNORECASE
        patterns[brand] = re.compile(rf"\b(?:{alternatives})\d*\b", flags)
    return patterns


def normalize_text(text: str) -> str:
    """
    Replace typographic hyphens with a plain "-" so aliases like "Audio-Technica" match.

    Args:
        text (str): Raw response text.

    Returns:
        str: Text with hyphen look-alikes replaced.
    """
    return _HYPHEN_VARIANTS.sub("-", text)


def brand_positions(text: str, patterns: dict[str, re.Pattern]) -> dict[str, int]:
    """
    Find where each mentioned brand first appears in the text.

    Args:
        text (str): Response text.
        patterns (dict[str, re.Pattern]): Output of compile_patterns.

    Returns:
        dict[str, int]: brand name -> character index of its first match.
            Brands that are not mentioned are left out.
    """
    clean = normalize_text(text)
    positions = {}
    for brand, pattern in patterns.items():
        match = pattern.search(clean)
        if match:
            positions[brand] = match.start()
    return positions


def mentioned_brands(text: str, patterns: dict[str, re.Pattern]) -> set[str]:
    """
    List the brands mentioned anywhere in the text.

    Args:
        text (str): Response text.
        patterns (dict[str, re.Pattern]): Output of compile_patterns.

    Returns:
        set[str]: Names of the brands mentioned at least once.
    """
    return set(brand_positions(text, patterns))


def first_mentioned(text: str, patterns: dict[str, re.Pattern]) -> str | None:
    """
    Find the brand that is named first in the text.

    Args:
        text (str): Response text.
        patterns (dict[str, re.Pattern]): Output of compile_patterns.

    Returns:
        str | None: The brand with the earliest match, or None if no brand is mentioned.
    """
    positions = brand_positions(text, patterns)
    if not positions:
        return None
    return min(positions, key=positions.get)
