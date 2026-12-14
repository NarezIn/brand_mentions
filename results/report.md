# AI search visibility: wireless headphones

**Data:** 200 responses = 20 prompts x 2 models (gpt-6.2-sol, gemini-4-hydrogen) x 5 runs, collected on 2026-12-14.

Rates below are the share of responses that name the brand, with 95% bootstrap confidence intervals that resample prompts (the 5 runs of a prompt are not independent).

## Key findings

1. **How often brands are named at all, and which ones.** Answers that named at least one tracked brand: 60% (95% CI 39%-79%) on gpt-6.2-sol; 92% (95% CI 83%-99%) on gemini-4-hydrogen. Most-mentioned brands: on gpt-6.2-sol: Anker 41%, Sony 34%, Bose 20%; on gemini-4-hydrogen: Sony 74%, Apple 59%, Bose 58%.

2. **Biggest gap between models.** Apple: 13% (95% CI 0%-27%) on gpt-6.2-sol vs 59% (95% CI 43%-75%) on gemini-4-hydrogen; the intervals do not overlap, so this is a clear difference. Across all 12 brands, 3 show a clear difference (non-overlapping intervals): Apple, Samsung, Sony.

3. **One run is not a result.** Asking the same prompt 5 times changed which brands were named: the share of prompts where at least one brand appeared in some runs but not others was 40% on gpt-6.2-sol; 80% on gemini-4-hydrogen. The least stable was Apple on gemini-4-hydrogen, which flipped on 55% of prompts.

## Descriptive only: personas

Largest persona-specific boosts: Sennheiser for audiophile prompts (100% vs 22% overall, 3 prompts); Bose for commuter prompts (100% vs 39% overall, 3 prompts); Apple for commuter prompts (93% vs 36% overall, 3 prompts). Each persona has only 3-4 prompts, so treat these as hypotheses to test with more prompts, not findings.

## How to read the intervals

summary.csv has two intervals per rate. The Wilson interval treats every response as independent, so it is too narrow when runs of the same prompt agree. The bootstrap interval resamples whole prompts, so it accounts for that; it is the one used above and in the chart. Calling a difference "clear" only when intervals don't overlap is deliberately conservative.
