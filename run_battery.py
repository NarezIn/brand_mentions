"""
Collect LLM answers to the prompt battery and save every raw response.

Usage:
    python run_battery.py --dry-run              # fake client, no API cost
    python run_battery.py --runs 1 --limit 1     # 2-call smoke test (1 prompt x 2 models)
    python run_battery.py                        # full run with the default models
    python run_battery.py --models A B --runs 3  # other models or run counts

Every response is appended to a JSONL file (one JSON object per line) as soon
as it arrives. Re-running the script skips (prompt_id, model, run)
combinations that are already saved, so an interrupted run can be resumed.
"""

import argparse
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Protocol
import zlib

from dotenv import load_dotenv
import openai

from extract import load_brands

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Each provider's newest "everyday" model as of December 2026, similar in price
# ($2/$10 vs $1.50/$7.50 per 1M input/output tokens), so the comparison is like-for-like.
DEFAULT_MODELS = ["gpt-6.2-sol", "gemini-4-hydrogen"]
DEFAULT_WORKERS = 8
DRY_RUN_MODELS = ["fake-model-a", "fake-model-b"]
REAL_OUT = Path("data/responses.jsonl")
DRY_RUN_OUT = Path("data/responses_dry_run.jsonl")


@dataclass
class Completion:
    """
    One model answer plus token counts (None when the API doesn't report them).

    total_tokens can exceed input + output when hidden "thinking" tokens are
    billed but not counted in output_tokens.
    """

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class LLMClient(Protocol):
    """Anything with a complete(model, prompt) method can be used as a client."""

    def complete(self, model: str, prompt: str) -> Completion:
        """
        Send one prompt to one model.

        Args:
            model (str): Model name.
            prompt (str): Prompt text.

        Returns:
            Completion: The model's answer.
        """
        ...


class EmptyResponseError(Exception):
    """The API returned no text. Retried, because saving "" would count as "no brands"."""


# Errors worth retrying: they are usually temporary. Anything else (bad key,
# unknown model, bad request) is a setup problem, so the run stops right away.
RETRYABLE_ERRORS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
    EmptyResponseError,
)


def provider_settings(model: str) -> tuple[str | None, str]:
    """
    Decide which endpoint and API key a model uses.

    Gemini offers an OpenAI-compatible endpoint, so both providers go through
    the same OpenAI SDK; only the base URL and key differ.

    Args:
        model (str): Model name, e.g. "gemini-3.8-flash" or "gpt-6.2-sol".

    Returns:
        tuple[str | None, str]: (base URL or None for OpenAI's default, name of the key's env variable).
    """
    if model.startswith("gemini"):
        return GEMINI_BASE_URL, "GEMINI_API_KEY"
    return None, "OPENAI_API_KEY"


class OpenAICompatibleClient:
    """Real client: calls OpenAI or Gemini through the OpenAI Python SDK."""

    def __init__(self) -> None:
        """Start with no SDK clients; one is created per provider on first use."""
        self._clients: dict[str, openai.OpenAI] = {}
        self._lock = threading.Lock()  # Worker threads may ask for a client at the same moment.

    def _client_for(self, model: str) -> openai.OpenAI:
        """
        Get (or create) the SDK client for the model's provider.

        Args:
            model (str): Model name.

        Returns:
            openai.OpenAI: A configured SDK client.
        """
        base_url, key_var = provider_settings(model)
        with self._lock:
            if key_var not in self._clients:
                api_key = os.environ.get(key_var)
                if not api_key:
                    raise RuntimeError(f"{key_var} is not set. Add it to your .env file.")
                # max_retries=0: our own call_with_retry handles retries, so they
                # are visible and tested instead of stacking with the SDK's.
                self._clients[key_var] = openai.OpenAI(
                    api_key=api_key, base_url=base_url, max_retries=0, timeout=180
                )
            return self._clients[key_var]

    def complete(self, model: str, prompt: str) -> Completion:
        """
        Ask the model one question, as a user would in a chat (no system prompt, default temperature).

        Args:
            model (str): Model name.
            prompt (str): Prompt text.

        Returns:
            Completion: The answer and token usage.
        """
        response = self._client_for(model).chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}]
        )
        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            total_tokens=usage.total_tokens if usage else None,
        )


class FakeClient:
    """
    Offline stand-in for an LLM that writes short synthetic recommendations.

    Each (model, prompt, brand) gets a fixed probability of being mentioned,
    so runs of the same prompt are correlated, as with real LLMs. Each call
    then draws, per brand, whether it is mentioned this time.
    """

    def __init__(self, brands: dict[str, dict], seed: int = 0) -> None:
        """
        Args:
            brands (dict[str, dict]): Output of extract.load_brands; earlier brands are more popular.
            seed (int): Seed for reproducible answers.
        """
        self.brands = brands
        self.seed = seed
        self.rng = random.Random(seed)

    def _stable_uniform(self, key: str, low: float, high: float) -> float:
        """
        Draw a number that is always the same for the same key.

        Args:
            key (str): Any text identifying what the number is for.
            low (float): Lower bound.
            high (float): Upper bound.

        Returns:
            float: A fixed pseudo-random number in [low, high].
        """
        return random.Random(zlib.crc32(f"{self.seed}|{key}".encode())).uniform(low, high)

    def _mention_probability(self, model: str, prompt: str, brand: str, rank: int) -> float:
        """
        Probability that the brand appears in one answer to this prompt from this model.

        Args:
            model (str): Model name.
            prompt (str): Prompt text.
            brand (str): Brand name.
            rank (int): Brand's position in brands.json (0 = most popular).

        Returns:
            float: Probability between 0.02 and 0.98.
        """
        base = 0.85 * 0.8**rank
        model_effect = self._stable_uniform(f"{model}|{brand}", -0.15, 0.15)
        prompt_effect = self._stable_uniform(f"{model}|{prompt}|{brand}", -0.3, 0.3)
        return min(0.98, max(0.02, base + model_effect + prompt_effect))

    def complete(self, model: str, prompt: str) -> Completion:
        """
        Write a synthetic answer that names a random set of brands.

        Args:
            model (str): Model name.
            prompt (str): Prompt text.

        Returns:
            Completion: The synthetic answer with rough word counts as token counts.
        """
        picked = [
            brand
            for rank, brand in enumerate(self.brands)
            if self.rng.random() < self._mention_probability(model, prompt, brand, rank)
        ]
        self.rng.shuffle(picked)
        lines = [f"- {self.rng.choice(self.brands[b]['aliases'])}: a solid pick here." for b in picked]
        text = "Here are a few options:\n" + "\n".join(lines) if lines else "Focus on fit and battery life."
        return Completion(text=text, input_tokens=len(prompt.split()), output_tokens=len(text.split()))


def call_with_retry(
    call: Callable[[], Completion],
    max_attempts: int = 5,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Completion:
    """
    Run an API call, retrying temporary errors with exponential backoff (2s, 4s, 8s, ...).

    Args:
        call (Callable[[], Completion]): The API call to make.
        max_attempts (int): Total attempts before giving up.
        base_delay (float): Wait before the first retry, in seconds; doubles each time.
        sleep (Callable[[float], None]): Wait function (tests pass a fake one).

    Returns:
        Completion: The first successful result.
    """
    for attempt in range(max_attempts):
        try:
            return call()
        except RETRYABLE_ERRORS as error:
            if attempt == max_attempts - 1:
                raise
            delay = base_delay * 2**attempt
            print(f"  {type(error).__name__}; retrying in {delay:.0f}s", file=sys.stderr)
            sleep(delay)
    raise AssertionError("unreachable")


def load_prompts(path: str | Path) -> list[dict[str, str]]:
    """
    Read the prompt battery.

    Args:
        path (str | Path): Path to prompts.csv.

    Returns:
        list[dict[str, str]]: One dict per row (prompt_id, prompt, intent, persona).
    """
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: str | Path) -> list[dict]:
    """
    Read saved responses, skipping lines that are not valid JSON (e.g. half-written after a crash).

    Args:
        path (str | Path): Path to the JSONL file.

    Returns:
        list[dict]: One dict per valid line; empty if the file doesn't exist.
    """
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"Skipping unreadable line {line_number} in {path}", file=sys.stderr)
    return records


def load_done_keys(path: str | Path) -> set[tuple[str, str, int]]:
    """
    Find which (prompt_id, model, run) combinations are already saved.

    Args:
        path (str | Path): Path to the JSONL file.

    Returns:
        set[tuple[str, str, int]]: Keys of saved responses.
    """
    return {(r["prompt_id"], r["model"], r["run"]) for r in read_jsonl(path)}


def ensure_trailing_newline(path: Path) -> None:
    """
    Make sure the next appended record starts on its own line, even after a crash mid-write.

    Args:
        path (Path): Path to the JSONL file.
    """
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            last_byte = f.read(1)
        if last_byte != b"\n":
            with open(path, "ab") as f:
                f.write(b"\n")


def build_jobs(
    prompts: list[dict[str, str]], models: list[str], runs: int
) -> list[tuple[dict[str, str], str, int]]:
    """
    List every (prompt, model, run) to collect, in run-major order.

    Run-major means all of run 1 comes before any of run 2, so stopping
    early still leaves data that is balanced across prompts and models.

    Args:
        prompts (list[dict[str, str]]): Prompt rows.
        models (list[str]): Model names.
        runs (int): Runs per prompt per model.

    Returns:
        list[tuple[dict[str, str], str, int]]: Jobs as (prompt row, model, run number).
    """
    return [(p, m, r) for r in range(1, runs + 1) for p in prompts for m in models]


def run_battery(
    prompts: list[dict[str, str]],
    models: list[str],
    runs: int,
    client: LLMClient,
    out_path: str | Path,
    sleep: Callable[[float], None] = time.sleep,
    workers: int = 1,
    max_failed_in_a_row: int = 3,
) -> dict[str, int]:
    """
    Collect every missing response and append each one to the JSONL file as soon as it arrives.

    Up to `workers` API calls run at the same time in threads (the work is
    mostly waiting on the network, so threads are enough). Only this
    function's own thread writes to the file, so lines never get mixed up.
    A new job starts only when a finished one has been handled, so at most
    `workers` calls are in flight and the run can stop cleanly.

    After `max_failed_in_a_row` failed jobs in a row (a sign of a lasting
    problem such as used-up credit), no new jobs start; calls already in
    flight finish, and re-running the script later fills in the gaps.

    Args:
        prompts (list[dict[str, str]]): Prompt rows (need prompt_id and prompt).
        models (list[str]): Model names.
        runs (int): Runs per prompt per model.
        client (LLMClient): Real or fake client.
        out_path (str | Path): JSONL file to append to.
        sleep (Callable[[float], None]): Wait function used between retries.
        workers (int): How many API calls may run at the same time.
        max_failed_in_a_row (int): Stop starting new jobs after this many failures in a row.

    Returns:
        dict[str, int]: Counts of saved, skipped (already saved), failed and
            not_attempted jobs, plus tokens used.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_keys(out_path)
    ensure_trailing_newline(out_path)
    counts = {"saved": 0, "skipped": 0, "failed": 0, "not_attempted": 0, "input_tokens": 0, "output_tokens": 0}
    todo = [job for job in build_jobs(prompts, models, runs) if (job[0]["prompt_id"], job[1], job[2]) not in done]
    counts["skipped"] = len(build_jobs(prompts, models, runs)) - len(todo)

    def collect(model: str, prompt_text: str) -> tuple[Completion, float]:
        """
        Make one API call with retries (runs in a worker thread) and time it.

        Args:
            model (str): Model name.
            prompt_text (str): Prompt text.

        Returns:
            tuple[Completion, float]: The non-empty answer and the seconds it took, retries included.
        """

        def attempt() -> Completion:
            """
            One API call that treats an empty answer as a retryable error.

            Returns:
                Completion: A non-empty answer.
            """
            completion = client.complete(model, prompt_text)
            if not completion.text.strip():
                raise EmptyResponseError(f"empty answer from {model}")
            return completion

        start = time.perf_counter()
        completion = call_with_retry(attempt, sleep=sleep)
        return completion, time.perf_counter() - start

    upcoming = iter(todo)
    in_flight: dict[Future, tuple[dict[str, str], str, int]] = {}
    failed_in_a_row, finished, stopping = 0, 0, False

    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:

        def start_next() -> None:
            """Hand the next job, if there is one, to a worker thread."""
            job = next(upcoming, None)
            if job is not None:
                in_flight[pool.submit(collect, job[1], job[0]["prompt"])] = job

        for _ in range(workers):
            start_next()
        while in_flight:
            finished_now, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished_now:
                prompt, model, run = in_flight.pop(future)
                finished += 1
                progress = f"[{finished}/{len(todo)}] {model} {prompt['prompt_id']} run {run}"
                try:
                    completion, latency = future.result()  # Re-raises non-retryable errors here.
                except RETRYABLE_ERRORS as error:
                    counts["failed"] += 1
                    failed_in_a_row += 1
                    print(f"{progress} FAILED: {type(error).__name__}: {error}", file=sys.stderr)
                else:
                    failed_in_a_row = 0
                    record = {
                        "prompt_id": prompt["prompt_id"],
                        "model": model,
                        "run": run,
                        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "response": completion.text,
                        "latency_s": round(latency, 2),
                        "input_tokens": completion.input_tokens,
                        "output_tokens": completion.output_tokens,
                        "total_tokens": completion.total_tokens,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()  # Write to disk now, so a crash loses at most the calls in flight.
                    counts["saved"] += 1
                    counts["input_tokens"] += completion.input_tokens or 0
                    counts["output_tokens"] += completion.output_tokens or 0
                    print(f"{progress} ({latency:.1f}s)")
                if failed_in_a_row >= max_failed_in_a_row and not stopping:
                    stopping = True
                    print(f"{failed_in_a_row} jobs failed in a row: stopping. Re-run later to resume.", file=sys.stderr)
                if not stopping:
                    start_next()

    counts["not_attempted"] = len(todo) - counts["saved"] - counts["failed"]
    return counts


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    Read command-line options.

    Args:
        argv (list[str] | None): Arguments (None means sys.argv).

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser = argparse.ArgumentParser(description="Collect LLM answers to the prompt battery.")
    parser.add_argument(
        "--models", nargs="+", help=f"Model names (default: {' '.join(DEFAULT_MODELS)})."
    )
    parser.add_argument("--runs", type=int, default=5, help="Runs per prompt per model (default 5).")
    parser.add_argument("--prompts", default="prompts.csv", help="Prompt CSV file.")
    parser.add_argument("--brands", default="brands.json", help="Brand JSON file (used by the fake client).")
    parser.add_argument("--out", type=Path, help="Output JSONL file.")
    parser.add_argument("--limit", type=int, help="Only use the first N prompts (for a cheap smoke test).")
    parser.add_argument("--dry-run", action="store_true", help="Use the fake client: no API calls, no cost.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the fake client.")
    parser.add_argument(
        "--workers", type=int,
        help=f"API calls running at the same time (default {DEFAULT_WORKERS}; 1 with --dry-run).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Run the battery from the command line.

    Args:
        argv (list[str] | None): Arguments (None means sys.argv).
    """
    args = parse_args(argv)
    prompts = load_prompts(args.prompts)[: args.limit]
    if args.dry_run:
        models = args.models or DRY_RUN_MODELS
        client: LLMClient = FakeClient(load_brands(args.brands), seed=args.seed)
        out = args.out or DRY_RUN_OUT
        # The fake client answers instantly, and one worker keeps its seeded answers reproducible.
        workers = args.workers or 1
    else:
        load_dotenv()  # Reads OPENAI_API_KEY / GEMINI_API_KEY from .env into the environment.
        models = args.models or DEFAULT_MODELS
        client = OpenAICompatibleClient()
        out = args.out or REAL_OUT
        workers = args.workers or DEFAULT_WORKERS
    start = time.perf_counter()
    counts = run_battery(prompts, models, args.runs, client, out, workers=workers)
    minutes = (time.perf_counter() - start) / 60
    print(
        f"\nDone in {minutes:.1f} min -> {out}\n"
        f"saved {counts['saved']}, skipped (already saved) {counts['skipped']}, "
        f"failed {counts['failed']}, not attempted {counts['not_attempted']}\n"
        f"tokens this session: {counts['input_tokens']} in, {counts['output_tokens']} out"
    )


if __name__ == "__main__":
    main()
