"""Tests for analyze.py: the per-response mention table, the summary and the report wording."""

from pathlib import Path

import pandas as pd
import pytest

import analyze
import run_battery
from extract import compile_patterns

PATTERNS = compile_patterns({"Sony": {"aliases": ["Sony"]}, "Bose": {"aliases": ["Bose"]}})

# Two models x two prompts x three runs, chosen so every number below is easy to check by hand.
ANSWERS = {
    ("A", "P1"): ["Sony then Bose", "Sony", "Sony"],
    ("A", "P2"): ["Bose", "No brand here", "Bose"],
    ("B", "P1"): ["Bose and Sony"] * 3,
    ("B", "P2"): ["No brand here"] * 3,
}


@pytest.fixture
def mentions() -> pd.DataFrame:
    """
    Build the mention table for the hand-made answers above.

    Returns:
        pd.DataFrame: One row per response x brand.
    """
    rows = [
        {"prompt_id": p, "model": m, "run": run, "response": text}
        for (m, p), texts in ANSWERS.items()
        for run, text in enumerate(texts, start=1)
    ]
    return analyze.build_mention_table(pd.DataFrame(rows), PATTERNS)


def row(summary: pd.DataFrame, model: str, brand: str) -> pd.Series:
    """
    Pick one model x brand row from the summary.

    Args:
        summary (pd.DataFrame): Output of analyze.summarize.
        model (str): Model name.
        brand (str): Brand name.

    Returns:
        pd.Series: The matching row.
    """
    return summary[(summary["model"] == model) & (summary["brand"] == brand)].iloc[0]


def test_mention_table_has_one_row_per_response_and_brand(mentions: pd.DataFrame) -> None:
    """12 responses x 2 brands = 24 rows."""
    assert len(mentions) == 24


def test_summary_rates_flips_and_first_mentions(mentions: pd.DataFrame) -> None:
    """Check each statistic against values worked out by hand."""
    summary = analyze.summarize(mentions, n_boot=200)
    bose_a = row(summary, "A", "Bose")
    assert bose_a["n_responses"] == 6 and bose_a["n_prompts"] == 2
    assert bose_a["mention_rate"] == pytest.approx(3 / 6)
    assert bose_a["flip_rate"] == pytest.approx(1.0)  # both prompts disagree across runs
    assert bose_a["first_mention_rate"] == pytest.approx(2 / 6)
    sony_a = row(summary, "A", "Sony")
    assert sony_a["flip_rate"] == pytest.approx(0.0)
    assert sony_a["first_mention_rate"] == pytest.approx(3 / 6)
    assert row(summary, "B", "Bose")["first_mention_rate"] == pytest.approx(3 / 6)


def test_summary_intervals_contain_the_rate(mentions: pd.DataFrame) -> None:
    """Both intervals should bracket the observed rate."""
    summary = analyze.summarize(mentions, n_boot=200)
    assert (summary["wilson_low"] <= summary["mention_rate"]).all()
    assert (summary["mention_rate"] <= summary["wilson_high"]).all()
    assert (summary["boot_low"] <= summary["mention_rate"]).all()
    assert (summary["mention_rate"] <= summary["boot_high"]).all()


def test_any_brand_flip_rate(mentions: pd.DataFrame) -> None:
    """Model A flips on both prompts (Bose), model B on neither."""
    rates = analyze.any_brand_flip_rate(mentions)
    assert rates["A"] == pytest.approx(1.0)
    assert rates["B"] == pytest.approx(0.0)


def test_any_brand_summary(mentions: pd.DataFrame) -> None:
    """Share of answers naming at least one tracked brand: A 5 of 6, B 3 of 6."""
    table = analyze.any_brand_summary(mentions, n_boot=200).set_index("model")
    assert table.loc["A", "rate"] == pytest.approx(5 / 6)
    assert table.loc["B", "rate"] == pytest.approx(3 / 6)
    assert (table["boot_low"] <= table["rate"]).all() and (table["rate"] <= table["boot_high"]).all()


def test_rates_by_group(mentions: pd.DataFrame) -> None:
    """Breakdown by persona: Sony is in every runner answer and no student answer."""
    prompts = pd.DataFrame({"prompt_id": ["P1", "P2"], "persona": ["runner", "student"]})
    table = analyze.rates_by_group(mentions, prompts, "persona")
    sony = table[table["brand"] == "Sony"].set_index("persona")["mention_rate"]
    assert sony["runner"] == pytest.approx(1.0)
    assert sony["student"] == pytest.approx(0.0)


def test_intervals_overlap() -> None:
    """Touching or crossing intervals overlap; separated ones do not."""
    assert analyze.intervals_overlap((0.1, 0.3), (0.25, 0.5))
    assert not analyze.intervals_overlap((0.1, 0.2), (0.3, 0.4))


def test_comparison_wording_is_honest() -> None:
    """Overlapping intervals must be reported as "no clear difference"."""
    summary = pd.DataFrame(
        [
            {"model": "A", "brand": "Sony", "mention_rate": 0.6, "boot_low": 0.4, "boot_high": 0.8},
            {"model": "B", "brand": "Sony", "mention_rate": 0.5, "boot_low": 0.3, "boot_high": 0.7},
            {"model": "A", "brand": "Bose", "mention_rate": 0.9, "boot_low": 0.8, "boot_high": 1.0},
            {"model": "B", "brand": "Bose", "mention_rate": 0.2, "boot_low": 0.1, "boot_high": 0.3},
        ]
    )
    assert "no clear difference" in analyze.compare_models_for_brand(summary, "Sony", "A", "B")
    bose = analyze.compare_models_for_brand(summary, "Bose", "A", "B")
    assert "clear difference" in bose and "no clear difference" not in bose


def test_full_dry_run_pipeline_writes_all_outputs(tmp_path: Path) -> None:
    """Fake collection -> analysis produces summary.csv, the plot and the report."""
    data = tmp_path / "responses.jsonl"
    out = tmp_path / "results"
    run_battery.main(["--dry-run", "--runs", "2", "--out", str(data)])
    analyze.main(["--dry-run", "--input", str(data), "--outdir", str(out), "--n-boot", "200"])
    summary = pd.read_csv(out / "summary.csv")
    assert len(summary) == 2 * 12
    assert (out / "mention_rates.png").stat().st_size > 0
    assert "synthetic" in (out / "report.md").read_text(encoding="utf-8").lower()
