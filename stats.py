"""
Statistics for brand mention rates.

Data shape used throughout: for one model x brand, `runs_by_prompt` is a list
with one entry per prompt, and each entry is that prompt's list of 0/1 values
(1 = the brand was mentioned in that run).
"""

from collections.abc import Sequence
import math

import numpy as np


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    95% Wilson score confidence interval for a proportion.

    Wilson is preferred over the textbook "p +/- 1.96 * SE" interval because
    it stays inside [0, 1] and behaves well for small n or rates near 0 or 1.
    It assumes the n trials are independent.

    Args:
        successes (int): Number of responses that mention the brand.
        n (int): Total number of responses.
        z (float): Normal quantile; 1.96 gives a 95% interval.

    Returns:
        tuple[float, float]: (lower, upper) bounds.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_ci(
    runs_by_prompt: Sequence[Sequence[int]],
    n_boot: int = 2000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[float, float]:
    """
    Percentile bootstrap interval for a mention rate, resampling prompts.

    Runs of the same prompt are correlated, so the independent unit is the
    prompt, not the response. Each bootstrap sample draws prompts with
    replacement, keeps all runs of every drawn prompt, and recomputes the
    pooled rate (total mentions / total responses).

    Args:
        runs_by_prompt (Sequence[Sequence[int]]): One list of 0/1 values per prompt.
        n_boot (int): Number of bootstrap resamples.
        seed (int): Random seed, so the interval is reproducible.
        level (float): Confidence level, e.g. 0.95.

    Returns:
        tuple[float, float]: (lower, upper) bounds.
    """
    hits = np.array([sum(runs) for runs in runs_by_prompt], dtype=float)
    sizes = np.array([len(runs) for runs in runs_by_prompt], dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(hits), size=(n_boot, len(hits)))
    rates = hits[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(rates, [tail, 100 - tail])
    return float(low), float(high)


def prompt_flipped(runs: Sequence[int]) -> bool:
    """
    Check whether a brand appeared in some runs of a prompt but not all.

    Args:
        runs (Sequence[int]): 0/1 values, one per run of the same prompt.

    Returns:
        bool: True if the runs disagree.
    """
    return 0 < sum(runs) < len(runs)


def flip_rate(runs_by_prompt: Sequence[Sequence[int]]) -> float:
    """
    Share of prompts whose runs disagree about mentioning the brand.

    Args:
        runs_by_prompt (Sequence[Sequence[int]]): One list of 0/1 values per prompt.

    Returns:
        float: Flipped prompts / all prompts.
    """
    flips = [prompt_flipped(runs) for runs in runs_by_prompt]
    return sum(flips) / len(flips)
