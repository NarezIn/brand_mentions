"""Tests for the statistics in stats.py."""

import pytest

from stats import bootstrap_ci, flip_rate, prompt_flipped, wilson_ci


def test_wilson_known_value_half() -> None:
    """5 of 10 gives (0.2366, 0.7634); values computed by hand from the Wilson formula."""
    low, high = wilson_ci(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)


def test_wilson_zero_successes() -> None:
    """0 of 10 gives (0, 0.2775): unlike the normal approximation, the upper bound is not 0."""
    low, high = wilson_ci(0, 10)
    assert low == pytest.approx(0.0, abs=1e-12)
    assert high == pytest.approx(0.2775, abs=1e-4)


def test_wilson_all_successes_is_mirror_image() -> None:
    """10 of 10 is the mirror image of 0 of 10."""
    low, high = wilson_ci(10, 10)
    assert low == pytest.approx(1 - 0.2775, abs=1e-4)
    assert high == pytest.approx(1.0, abs=1e-12)


def test_wilson_rejects_zero_trials() -> None:
    """A rate over zero trials is undefined."""
    with pytest.raises(ValueError):
        wilson_ci(0, 0)


def test_bootstrap_is_reproducible_with_same_seed() -> None:
    """The same seed must give exactly the same interval."""
    runs = [[1, 0, 1, 1, 0], [0, 0, 0, 1, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]
    assert bootstrap_ci(runs, seed=42) == bootstrap_ci(runs, seed=42)


def test_bootstrap_is_stable_across_seeds() -> None:
    """With 2,000 resamples the seed should barely matter (small Monte Carlo error)."""
    runs = [[1, 0, 1, 1, 0], [0, 0, 0, 1, 0], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0], [1, 0, 0, 1, 1]] * 4
    low_a, high_a = bootstrap_ci(runs, seed=1)
    low_b, high_b = bootstrap_ci(runs, seed=2)
    assert abs(low_a - low_b) < 0.03
    assert abs(high_a - high_b) < 0.03


def test_bootstrap_all_zero_gives_zero_interval() -> None:
    """If a brand is never mentioned, every resample has rate 0."""
    runs = [[0] * 5 for _ in range(20)]
    assert bootstrap_ci(runs, seed=42) == (0.0, 0.0)


def test_bootstrap_over_prompts_is_wider_than_wilson_for_clustered_data() -> None:
    """
    When runs of the same prompt agree (all-or-nothing), the 100 responses
    carry about as much information as 20 prompts. Wilson treats them as 100
    independent draws and is too narrow; the prompt-level bootstrap is not.
    """
    runs = [[1] * 5 for _ in range(10)] + [[0] * 5 for _ in range(10)]
    w_low, w_high = wilson_ci(50, 100)
    b_low, b_high = bootstrap_ci(runs, seed=42)
    assert (b_high - b_low) > 1.5 * (w_high - w_low)
    assert b_low < 0.5 < b_high


def test_prompt_flipped() -> None:
    """A prompt flips when the brand appears in some runs but not all."""
    assert prompt_flipped([1, 0, 1]) is True
    assert prompt_flipped([1, 1, 1]) is False
    assert prompt_flipped([0, 0, 0]) is False


def test_flip_rate() -> None:
    """Share of prompts that flipped: here 1 of 3."""
    assert flip_rate([[1, 1, 1], [0, 0, 0], [1, 0, 1]]) == pytest.approx(1 / 3)
