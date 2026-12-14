# AI Search Visibility Tracker: brand mentions across LLMs

When people ask a chatbot "what wireless earbuds should I buy?", which brands
does it name? This project measures that ("AI search visibility") for 12
headphone brands across two LLMs. It is built around one idea: **one run is
not a result.** LLM answers change from run to run, so every prompt is asked
several times and every rate comes with a confidence interval.

## What it does

1. **Collect** (`run_battery.py`): sends 20 realistic prompts to each model 5
   times (20 x 2 x 5 = 200 responses) and saves every raw answer to
   `data/responses.jsonl`.
2. **Extract** (`extract.py`): finds which brands each answer mentions, and
   which brand is named first, using whole-word regexes with aliases
   (AirPods -> Apple, Soundcore -> Anker, Galaxy Buds -> Samsung, ...).
3. **Analyze** (`analyze.py` + `stats.py`): for every model x brand computes
   the mention rate, a Wilson 95% CI, a bootstrap 95% CI over prompts, the
   first-mention rate and the run-to-run flip rate. It then writes
   `results/summary.csv`, `results/mention_rates.png` and `results/report.md`.

## Project layout

```
prompts.csv          20 prompts tagged by intent and persona (no brand names in them)
brands.json          12 brands and their aliases
run_battery.py       collection: real client, fake client, retries, resume
extract.py           brand detection
stats.py             Wilson CI, prompt-level bootstrap, flip rate
analyze.py           tables, chart and report
tests/               pytest tests (no test calls a real API)
data/                saved responses
results/             outputs of the real run
```

## How to run

### 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python -m pytest                # all tests should pass
```

### 2. Dry run (free, no API key)

A fake client writes synthetic answers, so you can run the whole pipeline
without spending money. Its output goes to separate paths
(`data/responses_dry_run.jsonl`, `results_dry_run/`) so it never mixes with
real data, and the chart and report are labeled as synthetic.

```bash
python run_battery.py --dry-run
python analyze.py --dry-run
```

### 3. Real run

Copy `.env.example` to `.env` and paste your keys there (`.env` is in
`.gitignore`, so the keys are never committed):

```
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=...
```

The default models are `gpt-6.2-sol` (OpenAI) and `gemini-4-hydrogen`
(Google): each provider's newest "everyday" model as of December 2026, at
similar prices ($2/$10 vs $1.50/$7.50 per 1M input/output tokens). Model
names starting with `gemini` go to Google's OpenAI-compatible endpoint; all
others go to OpenAI. Use `--models` to pick others. Start with a 2-call smoke
test, then run everything:

```bash
python run_battery.py --runs 1 --limit 1   # 2 calls: checks keys and model names
python run_battery.py                      # the other 198
```

By default 8 calls run at the same time (`--workers 8`), which cuts the run
from about an hour to a few minutes. If 3 jobs fail in a row (for example,
credit ran out), the script stops starting new ones.

The smoke-test answers count as part of the full run, because the script
skips every (prompt, model, run) that is already saved. For the same reason,
if the run is interrupted, run the same command again to resume.

### 4. Analysis

```bash
python analyze.py
```

## Results (run of 2026-12-14)

200 responses: 20 prompts x 2 models x 5 runs. The run took 4.7 minutes with
8 parallel calls and cost about $2.10 at list prices. Full write-up:
[`results/report.md`](results/report.md); all numbers: [`results/summary.csv`](results/summary.csv).

![Brand mention rate by model](results/mention_rates.png)

- **Gemini names brands far more often.** 92% of gemini-4-hydrogen answers
  named at least one tracked brand (95% CI 83-99%), vs 60% for gpt-6.2-sol
  (39-79%). GPT often gave brand-free buying advice.
- **Clear differences for 3 of 12 brands.** Apple: 59% on Gemini vs 13% on GPT
  (non-overlapping CIs; the gap holds when counting only "AirPods": 48% vs
  13%). Sony and Samsung also differ clearly. For the other 9 brands the
  intervals overlap, so there is no clear difference.
- **One run is not a result.** For 40% (GPT) and 80% (Gemini) of prompts, at
  least one brand appeared in some of the 5 runs but not others.
- **Correlated runs matter.** The prompt-level bootstrap intervals are about
  1.9x as wide as Wilson intervals that treat all 100 responses as independent.
- **Descriptive only:** budget-shopper prompts named Anker in 88% of answers
  (vs 43% overall), but that is 4 prompts.

## Method, and why it's designed this way

- **Repeated runs.** The same prompt can name Sony in one run and not the next.
  Five runs per prompt turn "did it mention Sony?" into "how often does it?".
- **Bootstrap over prompts, not responses.** The 5 runs of a prompt are not
  independent: they tend to agree. Treating 100 responses as 100 independent
  draws (as the Wilson interval does) makes intervals too narrow. The bootstrap
  resamples the 20 prompts with replacement, keeping each prompt's runs
  together, so the interval reflects how many independent questions we really
  asked. It uses 2,000 resamples and a fixed seed (42) so results are
  reproducible. Both intervals are in `summary.csv`; the chart and report use
  the bootstrap one.
- **Honest comparisons.** A difference between models is called "clear" only
  if the two bootstrap intervals don't overlap. Otherwise the report says there
  is no clear difference.
- **Flip rate.** The share of prompts where a brand appears in some runs but not
  all: a direct measure of how unstable a single answer is.
- **First-mention rate.** Being named first matters, since readers skim. It's
  the share of answers where the brand is the first one named.
- **Prompts never name a brand**, so every mention is unprompted. They vary in
  intent (informational / comparison / purchase) and persona (student, runner,
  commuter, gamer, audiophile, budget shopper).
- **Realistic API settings.** Each prompt is sent as a single user message
  with no system prompt and the model's default temperature and reasoning
  effort, as close as the API gets to a person typing into a chat app.
- **Comparable models.** Both defaults are the provider's newest mainstream
  "everyday" model at a similar price, rather than the cheapest or the
  flagship tier, so the comparison is like-for-like.
- **Robust collection.** Each answer is written to disk as soon as it arrives,
  so a crash loses at most one call. Temporary errors (rate limits, timeouts,
  server errors, empty answers) are retried with exponential backoff (2s, 4s,
  8s, 16s). Setup errors such as a bad key or model name stop the run at once.
  Runs are collected in run-major order (all of run 1 before run 2), so a
  partial dataset is still balanced.
- **Concurrency without chaos.** Calls run in a pool of 8 threads (the work is
  waiting on the network, so threads are enough). Only the main thread writes
  to the file, so lines never interleave, and a new call starts only when a
  finished one has been handled, so there are never more than 8 in flight.
  After 3 failed jobs in a row the run stops starting new calls instead of
  spending ~30 seconds retrying each remaining one.
- **Brand matching.** Whole-word, case-insensitive matching of aliases:
  "pineapple" is not Apple, "Sonyx" is not Sony, "Sony's" is Sony, and model
  numbers glued onto a name ("Galaxy Buds3") still count. Beats is matched
  case-sensitively so "beats per minute" doesn't count. Typographic hyphens are
  normalized, so "Audio‑Technica" matches.

## Limitations

- **Small prompt set.** 20 prompts in one category. The bootstrap intervals are
  wide because 20 is a small number of independent questions. Persona and
  intent breakdowns have only 3-7 prompts each, so they are descriptive only.
- **One category.** Results for headphones may not carry over to other products.
- **Results change over time.** Providers update models, so this is a
  snapshot. Each response is timestamped.
- **API is not the consumer app.** Chat apps add system prompts, memory and
  live web search; the bare API has none of these.
- **Regex can miss indirect mentions.** "The XM5s" or "Momentum 4" without the
  brand name are not counted, and a sentence that starts "Beats per minute..."
  would be counted wrongly. (A check of the real answers found no answer that
  named such products without also naming a tracked brand.)
- **A mention is not a recommendation.** A brand named in a "skip this one"
  sentence still counts, and so do side remarks: 11 of Gemini's Apple mentions
  were about Apple's AAC codec or iPhones, not headphones.
- **Fixed brand list.** 45% (GPT) and 63% (Gemini) of answers also named
  brands outside the list, most often EarFun, Focal, HyperX, SteelSeries,
  Bowers & Wilkins and Edifier. Gaming prompts lean on gaming brands the list
  doesn't track.
- **Overlap rule is conservative.** Non-overlapping intervals is a strict test;
  a paired bootstrap of the difference between models would be more sensitive.
