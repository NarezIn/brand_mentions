"""Tests for collection in run_battery.py: resumability, retries and client routing.

No test here touches the network: every test uses a fake client.
"""

import json
from pathlib import Path
import time

import httpx2
import openai
import pytest

from extract import load_brands
from run_battery import (
    DEFAULT_MODELS,
    Completion,
    FakeClient,
    OpenAICompatibleClient,
    call_with_retry,
    load_done_keys,
    main,
    provider_settings,
    read_jsonl,
    run_battery,
)

PROMPTS = [
    {"prompt_id": "P01", "prompt": "Best earbuds for running?"},
    {"prompt_id": "P02", "prompt": "Best headphones for flights?"},
]
MODELS = ["model-a", "model-b"]


def no_sleep(seconds: float) -> None:
    """
    Stand-in for time.sleep so retry tests run instantly.

    Args:
        seconds (float): Ignored.
    """


def connection_error() -> openai.APIConnectionError:
    """
    Build the kind of transient network error the OpenAI SDK raises.

    Returns:
        openai.APIConnectionError: A retryable error.
    """
    return openai.APIConnectionError(request=httpx2.Request("POST", "https://example.test"))


class CountingClient:
    """Fake LLM client that records every call and always gives the same answer."""

    def __init__(self, text: str = "Sony and Bose are both good.") -> None:
        """
        Set up an empty call log.

        Args:
            text (str): The answer to return on every call.
        """
        self.text = text
        self.calls: list[tuple[str, str]] = []

    def complete(self, model: str, prompt: str) -> Completion:
        """
        Record the call and return the fixed answer.

        Args:
            model (str): Model name.
            prompt (str): Prompt text.

        Returns:
            Completion: The fixed answer.
        """
        self.calls.append((model, prompt))
        return Completion(text=self.text)


class FlakyClient:
    """Fake client that fails with a connection error a set number of times, then works."""

    def __init__(self, failures: int) -> None:
        """
        Args:
            failures (int): How many calls fail before the first success.
        """
        self.failures_left = failures
        self.calls = 0

    def complete(self, model: str, prompt: str) -> Completion:
        """
        Fail while failures are left, then return an answer.

        Args:
            model (str): Model name.
            prompt (str): Prompt text.

        Returns:
            Completion: An answer, once the failures are used up.
        """
        self.calls += 1
        if self.failures_left > 0:
            self.failures_left -= 1
            raise connection_error()
        return Completion(text="Anker is great value.")


def test_saves_one_record_per_job_with_required_fields(tmp_path: Path) -> None:
    """2 prompts x 2 models x 3 runs = 12 records, each with the required fields."""
    out = tmp_path / "responses.jsonl"
    counts = run_battery(PROMPTS, MODELS, 3, CountingClient(), out)
    records = read_jsonl(out)
    assert counts["saved"] == 12
    assert len(records) == 12
    for record in records:
        assert {"prompt_id", "model", "run", "timestamp", "response"} <= set(record)


def test_records_token_usage_for_cost_tracking(tmp_path: Path) -> None:
    """
    Each record keeps input, output and total tokens. total_tokens can be larger
    than input + output when a provider bills hidden "thinking" tokens separately.
    """

    class UsageClient(CountingClient):
        """Fake client that reports token usage like a real API."""

        def complete(self, model: str, prompt: str) -> Completion:
            """
            Answer with fixed token counts, including 50 hidden thinking tokens.

            Args:
                model (str): Model name.
                prompt (str): Prompt text.

            Returns:
                Completion: The fixed answer with usage.
            """
            return Completion(text="Sony.", input_tokens=10, output_tokens=20, total_tokens=80)

    out = tmp_path / "responses.jsonl"
    run_battery(PROMPTS[:1], ["model-a"], 1, UsageClient(), out)
    record = read_jsonl(out)[0]
    assert (record["input_tokens"], record["output_tokens"], record["total_tokens"]) == (10, 20, 80)


def test_jobs_run_in_run_major_order(tmp_path: Path) -> None:
    """All of run 1 is collected before any of run 2."""
    out = tmp_path / "responses.jsonl"
    run_battery(PROMPTS, MODELS, 2, CountingClient(), out)
    assert [r["run"] for r in read_jsonl(out)] == [1, 1, 1, 1, 2, 2, 2, 2]


def test_rerun_skips_everything_already_saved(tmp_path: Path) -> None:
    """Running the same battery twice makes no new calls the second time."""
    out = tmp_path / "responses.jsonl"
    run_battery(PROMPTS, MODELS, 3, CountingClient(), out)
    second = CountingClient()
    counts = run_battery(PROMPTS, MODELS, 3, second, out)
    assert second.calls == []
    assert counts["skipped"] == 12
    assert len(read_jsonl(out)) == 12


def test_adding_runs_only_collects_the_new_runs(tmp_path: Path) -> None:
    """Going from 2 to 3 runs only calls the API for run 3."""
    out = tmp_path / "responses.jsonl"
    run_battery(PROMPTS, MODELS, 2, CountingClient(), out)
    second = CountingClient()
    run_battery(PROMPTS, MODELS, 3, second, out)
    assert len(second.calls) == 4
    keys = [(r["prompt_id"], r["model"], r["run"]) for r in read_jsonl(out)]
    assert len(keys) == len(set(keys)) == 12


def test_retry_recovers_with_exponential_backoff() -> None:
    """Two transient failures, then success; waits double each time (2s, 4s)."""
    client = FlakyClient(failures=2)
    waits: list[float] = []
    result = call_with_retry(lambda: client.complete("m", "p"), sleep=waits.append)
    assert result.text == "Anker is great value."
    assert waits == [2.0, 4.0]


def test_failed_job_is_skipped_then_filled_in_on_resume(tmp_path: Path) -> None:
    """If every retry fails, nothing is saved; the next run collects that job."""
    out = tmp_path / "responses.jsonl"
    counts = run_battery(PROMPTS[:1], ["model-a"], 1, FlakyClient(failures=99), out, sleep=no_sleep)
    assert counts["failed"] == 1
    assert read_jsonl(out) == []
    retry_client = CountingClient()
    run_battery(PROMPTS[:1], ["model-a"], 1, retry_client, out)
    assert len(retry_client.calls) == 1
    assert len(read_jsonl(out)) == 1


def test_stops_after_three_failed_jobs_in_a_row(tmp_path: Path) -> None:
    """
    A persistent problem (e.g. credit ran out) makes every job fail. Stop after
    3 failed jobs in a row instead of retrying every remaining job for ~30s each.
    """
    out = tmp_path / "responses.jsonl"
    client = FlakyClient(failures=10**6)
    counts = run_battery(PROMPTS, MODELS, 3, client, out, sleep=no_sleep)
    assert counts["failed"] == 3
    assert counts["not_attempted"] == 9
    assert client.calls == 3 * 5  # 3 jobs x 5 attempts each
    retry_client = CountingClient()
    run_battery(PROMPTS, MODELS, 3, retry_client, out)
    assert len(retry_client.calls) == 12  # Resume picks up everything that was missed.


def test_a_success_resets_the_failure_streak(tmp_path: Path) -> None:
    """Two failed jobs followed by a success is not a persistent problem, so the run continues."""
    out = tmp_path / "responses.jsonl"
    counts = run_battery(PROMPTS, MODELS, 3, FlakyClient(failures=10), out, sleep=no_sleep)
    assert counts["failed"] == 2
    assert counts["saved"] == 10
    assert counts["not_attempted"] == 0


def test_concurrent_workers_save_every_job_exactly_once(tmp_path: Path) -> None:
    """With 4 workers, all 12 jobs are saved once each and the file still parses."""
    out = tmp_path / "responses.jsonl"
    client = CountingClient()
    counts = run_battery(PROMPTS, MODELS, 3, client, out, workers=4)
    keys = [(r["prompt_id"], r["model"], r["run"]) for r in read_jsonl(out)]
    assert counts["saved"] == 12
    assert len(client.calls) == 12
    assert len(keys) == len(set(keys)) == 12


def test_workers_actually_run_in_parallel(tmp_path: Path) -> None:
    """8 calls of 0.3s each take ~2.4s one by one but ~0.3s with 8 workers."""

    class SlowClient(CountingClient):
        """Fake client that takes 0.3 seconds per call, like a (very fast) real API."""

        def complete(self, model: str, prompt: str) -> Completion:
            """
            Wait 0.3 seconds, then answer.

            Args:
                model (str): Model name.
                prompt (str): Prompt text.

            Returns:
                Completion: The fixed answer.
            """
            time.sleep(0.3)
            return super().complete(model, prompt)

    start = time.perf_counter()
    run_battery(PROMPTS, MODELS, 2, SlowClient(), tmp_path / "r.jsonl", workers=8)
    assert time.perf_counter() - start < 1.5


def test_non_retryable_error_stops_the_run(tmp_path: Path) -> None:
    """Errors that retrying cannot fix (e.g. bad configuration) are raised right away."""

    class BrokenClient:
        """Fake client with a configuration problem."""

        calls = 0

        def complete(self, model: str, prompt: str) -> Completion:
            """
            Always fail with a non-retryable error.

            Args:
                model (str): Model name.
                prompt (str): Prompt text.

            Returns:
                Completion: Never returns.
            """
            BrokenClient.calls += 1
            raise ValueError("bad model name")

    with pytest.raises(ValueError):
        run_battery(PROMPTS, MODELS, 1, BrokenClient(), tmp_path / "r.jsonl", sleep=no_sleep)
    assert BrokenClient.calls == 1


def test_empty_response_is_retried(tmp_path: Path) -> None:
    """An empty answer would silently count as "no brands", so it is retried instead."""

    class EmptyOnceClient(CountingClient):
        """Returns an empty answer on the first call only."""

        def complete(self, model: str, prompt: str) -> Completion:
            """
            Return "" the first time, then a real answer.

            Args:
                model (str): Model name.
                prompt (str): Prompt text.

            Returns:
                Completion: Empty first, then the fixed answer.
            """
            result = super().complete(model, prompt)
            return Completion(text="") if len(self.calls) == 1 else result

    out = tmp_path / "responses.jsonl"
    run_battery(PROMPTS[:1], ["model-a"], 1, EmptyOnceClient(), out, sleep=no_sleep)
    assert read_jsonl(out)[0]["response"] == "Sony and Bose are both good."


def test_truncated_last_line_from_a_crash_is_ignored(tmp_path: Path) -> None:
    """A half-written line (crash mid-write) is skipped, and new lines still parse."""
    out = tmp_path / "responses.jsonl"
    good = {"prompt_id": "P01", "model": "model-a", "run": 1, "timestamp": "t", "response": "Sony"}
    out.write_text(json.dumps(good) + "\n" + '{"prompt_id": "P0', encoding="utf-8")
    assert load_done_keys(out) == {("P01", "model-a", 1)}
    run_battery(PROMPTS[:1], ["model-a"], 2, CountingClient(), out)
    assert [(r["prompt_id"], r["run"]) for r in read_jsonl(out)] == [("P01", 1), ("P01", 2)]


def test_gemini_models_route_to_google_endpoint() -> None:
    """Model names starting with "gemini" use Google's OpenAI-compatible endpoint and key."""
    base_url, key_var = provider_settings("gemini-4-hydrogen")
    assert "generativelanguage.googleapis.com" in base_url
    assert key_var == "GEMINI_API_KEY"
    assert provider_settings("gpt-6.2-sol") == (None, "OPENAI_API_KEY")


def test_default_models_are_one_openai_and_one_gemini() -> None:
    """The default battery compares one OpenAI model with one Gemini model."""
    assert [provider_settings(m)[1] for m in DEFAULT_MODELS] == ["OPENAI_API_KEY", "GEMINI_API_KEY"]


def test_missing_key_raises_clear_error_and_never_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without GEMINI_API_KEY we must fail, not quietly send the OpenAI key to Google."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-be-used")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        OpenAICompatibleClient().complete("gemini-4-hydrogen", "hi")


def test_fake_client_is_reproducible() -> None:
    """Two fake clients with the same seed write the same answers."""
    brands = load_brands("brands.json")
    a, b = FakeClient(brands, seed=7), FakeClient(brands, seed=7)
    answers_a = [a.complete("m", "best earbuds?").text for _ in range(5)]
    answers_b = [b.complete("m", "best earbuds?").text for _ in range(5)]
    assert answers_a == answers_b
    assert all(answer.strip() for answer in answers_a)


def test_dry_run_cli_end_to_end_and_resumable(tmp_path: Path) -> None:
    """--dry-run collects 20 prompts x 2 models x 2 runs = 80 responses; a rerun adds none."""
    out = tmp_path / "dry.jsonl"
    main(["--dry-run", "--runs", "2", "--out", str(out)])
    assert len(read_jsonl(out)) == 80
    main(["--dry-run", "--runs", "2", "--out", str(out)])
    assert len(read_jsonl(out)) == 80
