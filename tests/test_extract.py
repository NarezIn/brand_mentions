"""Tests for brand detection in extract.py, focused on tricky edge cases."""

import pytest

from extract import compile_patterns, first_mentioned, load_brands, mentioned_brands


@pytest.fixture(scope="module")
def patterns() -> dict:
    """
    Compile the regex patterns for the real brands.json once for all tests.

    Returns:
        dict: brand name -> compiled regex pattern.
    """
    return compile_patterns(load_brands("brands.json"))


def test_brands_file_has_all_twelve_brands() -> None:
    """brands.json should list 12 brands, each with at least one alias."""
    brands = load_brands("brands.json")
    assert len(brands) == 12
    assert all(len(info["aliases"]) >= 1 for info in brands.values())


def test_pineapple_is_not_apple(patterns: dict) -> None:
    """A brand name inside a longer word must not count."""
    assert "Apple" not in mentioned_brands("I love pineapple on pizza.", patterns)


def test_alias_maps_to_brand(patterns: dict) -> None:
    """Product-line aliases count as mentions of the parent brand."""
    found = mentioned_brands("Try AirPods Pro or Soundcore Liberty 4.", patterns)
    assert found == {"Apple", "Anker"}


def test_beats_per_minute_is_not_beats(patterns: dict) -> None:
    """Beats is matched case-sensitively, so the lowercase word is ignored."""
    assert "Beats" not in mentioned_brands("Match your beats per minute to your pace.", patterns)


def test_capitalized_beats_and_powerbeats_count(patterns: dict) -> None:
    """The real brand name and its Powerbeats line both count as Beats."""
    assert "Beats" in mentioned_brands("The Beats Studio Buds are fine.", patterns)
    assert "Beats" in mentioned_brands("Runners like Powerbeats Pro 2.", patterns)


def test_possessive_counts(patterns: dict) -> None:
    """"Sony's" is still a mention of Sony."""
    assert "Sony" in mentioned_brands("Sony's WH-1000XM5 is great.", patterns)


def test_longer_word_does_not_count(patterns: dict) -> None:
    """"Sonyx" is a different word, not Sony."""
    assert "Sony" not in mentioned_brands("The Sonyx X1 is a made-up product.", patterns)


def test_matching_ignores_case_by_default(patterns: dict) -> None:
    """Most brands match regardless of capitalization."""
    assert "Bose" in mentioned_brands("bose quietcomfort ultra", patterns)


def test_model_number_glued_to_alias(patterns: dict) -> None:
    """Official names like "Galaxy Buds3 Pro" glue a digit onto the alias."""
    assert "Samsung" in mentioned_brands("The Galaxy Buds3 Pro are solid.", patterns)


def test_typographic_hyphen_is_normalized(patterns: dict) -> None:
    """LLMs often write a non-breaking hyphen (U+2011) inside names."""
    assert "Audio-Technica" in mentioned_brands("The Audio‑Technica ATH-M50xBT2.", patterns)


def test_no_brands_gives_empty_set(patterns: dict) -> None:
    """A response with no brand names has no mentions."""
    assert mentioned_brands("Look for good battery life and comfort.", patterns) == set()


def test_first_mentioned_brand(patterns: dict) -> None:
    """The first brand is the one whose earliest mention comes first in the text."""
    text = "Bose is comfy, but Sony wins. Bose also has good ANC."
    assert first_mentioned(text, patterns) == "Bose"


def test_first_mentioned_uses_alias_position(patterns: dict) -> None:
    """An alias (AirPods) counts for the first-mention position too."""
    assert first_mentioned("AirPods are easy; Sony sounds better.", patterns) == "Apple"


def test_first_mentioned_none_when_no_brand(patterns: dict) -> None:
    """With no brands mentioned there is no first brand."""
    assert first_mentioned("Get whatever fits your ears.", patterns) is None
