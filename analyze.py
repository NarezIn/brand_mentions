"""
Turn saved LLM responses into brand-visibility statistics, a chart and a short report.

Usage:
    python analyze.py              # real data:  data/responses.jsonl -> results/
    python analyze.py --dry-run    # fake data:  data/responses_dry_run.jsonl -> results_dry_run/

Outputs: summary.csv (one row per model x brand), mention_rates.png,
report.md, plus by_persona.csv and by_intent.csv (descriptive breakdowns).
"""

import argparse
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")  # Draw to files only; no window needed.
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
import pandas as pd  # noqa: E402

from extract import compile_patterns, first_mentioned, load_brands, mentioned_brands  # noqa: E402
from run_battery import read_jsonl  # noqa: E402
from stats import bootstrap_ci, flip_rate, prompt_flipped, wilson_ci  # noqa: E402

# Colors from a colorblind-checked categorical palette; one per model, in a fixed order.
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MODEL_MARKERS = ["o", "s", "D", "^"]  # Shape as a second cue, so identity is not color-only.
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"


def load_responses(path: str | Path) -> pd.DataFrame:
    """
    Load saved responses into a table.

    Args:
        path (str | Path): Path to the JSONL file written by run_battery.py.

    Returns:
        pd.DataFrame: One row per response.
    """
    records = read_jsonl(path)
    if not records:
        raise SystemExit(f"No responses found in {path}. Run run_battery.py first.")
    return pd.DataFrame(records)


def build_mention_table(responses: pd.DataFrame, patterns: dict[str, re.Pattern]) -> pd.DataFrame:
    """
    Expand responses into one row per response x brand with 0/1 flags.

    Args:
        responses (pd.DataFrame): Needs prompt_id, model, run, response.
        patterns (dict[str, re.Pattern]): Output of extract.compile_patterns.

    Returns:
        pd.DataFrame: Columns prompt_id, model, run, brand, mentioned (0/1), first (0/1).
    """
    rows = []
    for r in responses.itertuples(index=False):
        found = mentioned_brands(r.response, patterns)
        first = first_mentioned(r.response, patterns)
        for brand in patterns:
            rows.append(
                {
                    "prompt_id": r.prompt_id,
                    "model": r.model,
                    "run": r.run,
                    "brand": brand,
                    "mentioned": int(brand in found),
                    "first": int(brand == first),
                }
            )
    return pd.DataFrame(rows)


def runs_by_prompt(group: pd.DataFrame) -> list[list[int]]:
    """
    Regroup one model x brand's rows as one list of 0/1 run results per prompt.

    Args:
        group (pd.DataFrame): Mention-table rows for a single model and brand.

    Returns:
        list[list[int]]: One list per prompt, e.g. [[1, 1, 0, 1, 1], [0, 0, 0, 0, 0], ...].
    """
    return [g.sort_values("run")["mentioned"].tolist() for _, g in group.groupby("prompt_id")]


def summarize(mentions: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Compute every statistic per model x brand.

    Args:
        mentions (pd.DataFrame): Output of build_mention_table.
        n_boot (int): Bootstrap resamples.
        seed (int): Bootstrap seed, for reproducible intervals.

    Returns:
        pd.DataFrame: One row per model x brand with rates, both intervals,
            first-mention rate and flip rate.
    """
    rows = []
    for (model, brand), group in mentions.groupby(["model", "brand"], sort=False):
        per_prompt = runs_by_prompt(group)
        hits, n = int(group["mentioned"].sum()), len(group)
        w_low, w_high = wilson_ci(hits, n)
        b_low, b_high = bootstrap_ci(per_prompt, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "model": model,
                "brand": brand,
                "n_responses": n,
                "n_prompts": len(per_prompt),
                "mentions": hits,
                "mention_rate": hits / n,
                "wilson_low": w_low,
                "wilson_high": w_high,
                "boot_low": b_low,
                "boot_high": b_high,
                "first_mention_rate": group["first"].mean(),
                "flip_rate": flip_rate(per_prompt),
            }
        )
    return pd.DataFrame(rows)


def any_brand_flip_rate(mentions: pd.DataFrame) -> pd.Series:
    """
    Per model, the share of prompts where at least one brand appeared in some runs but not all.

    Args:
        mentions (pd.DataFrame): Output of build_mention_table.

    Returns:
        pd.Series: model -> share of prompts with any flip.
    """
    flipped = mentions.groupby(["model", "prompt_id", "brand"], sort=False)["mentioned"].agg(
        lambda s: prompt_flipped(s.tolist())
    )
    return flipped.groupby(["model", "prompt_id"], sort=False).any().groupby("model", sort=False).mean()


def any_brand_summary(mentions: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Per model, the share of answers that name at least one tracked brand, with a bootstrap CI.

    This separates "does the model name brands at all?" from "which brands does it name?".

    Args:
        mentions (pd.DataFrame): Output of build_mention_table.
        n_boot (int): Bootstrap resamples.
        seed (int): Bootstrap seed.

    Returns:
        pd.DataFrame: Columns model, rate, boot_low, boot_high.
    """
    per_answer = mentions.groupby(["model", "prompt_id", "run"], sort=False)["mentioned"].max().reset_index()
    rows = []
    for model, group in per_answer.groupby("model", sort=False):
        low, high = bootstrap_ci(runs_by_prompt(group), n_boot=n_boot, seed=seed)
        rows.append({"model": model, "rate": group["mentioned"].mean(), "boot_low": low, "boot_high": high})
    return pd.DataFrame(rows)


def rates_by_group(mentions: pd.DataFrame, prompts: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Mention rate per brand within each persona or intent, pooled across models.

    Descriptive only: each persona covers just 3-4 prompts.

    Args:
        mentions (pd.DataFrame): Output of build_mention_table.
        prompts (pd.DataFrame): Prompt table with prompt_id and the column.
        column (str): "persona" or "intent".

    Returns:
        pd.DataFrame: Columns column, brand, n_prompts, mention_rate.
    """
    merged = mentions.merge(prompts[["prompt_id", column]], on="prompt_id")
    return (
        merged.groupby([column, "brand"])
        .agg(n_prompts=("prompt_id", "nunique"), mention_rate=("mentioned", "mean"))
        .reset_index()
    )


def intervals_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """
    Check whether two intervals share any point.

    Args:
        a (tuple[float, float]): (low, high).
        b (tuple[float, float]): (low, high).

    Returns:
        bool: True if they overlap or touch.
    """
    return a[0] <= b[1] and b[0] <= a[1]


def pct(x: float) -> str:
    """
    Format a proportion as a whole percentage.

    Args:
        x (float): Proportion between 0 and 1.

    Returns:
        str: e.g. "42%".
    """
    return f"{x:.0%}"


def rate_with_ci(row: pd.Series) -> str:
    """
    Format a mention rate with its bootstrap interval.

    Args:
        row (pd.Series): Summary row with mention_rate, boot_low, boot_high.

    Returns:
        str: e.g. "42% (95% CI 30-55%)".
    """
    return f"{pct(row['mention_rate'])} (95% CI {pct(row['boot_low'])}-{pct(row['boot_high'])})"


def compare_models_for_brand(summary: pd.DataFrame, brand: str, model_a: str, model_b: str) -> str:
    """
    Describe one brand's rate on two models, and say plainly whether the difference is clear.

    "Clear" means the two 95% bootstrap intervals do not overlap. This is a
    conservative rule: overlap does not prove the models are the same, only
    that this sample can't tell them apart.

    Args:
        summary (pd.DataFrame): Output of summarize.
        brand (str): Brand name.
        model_a (str): First model.
        model_b (str): Second model.

    Returns:
        str: One sentence.
    """
    rows = summary[summary["brand"] == brand].set_index("model")
    a, b = rows.loc[model_a], rows.loc[model_b]
    if intervals_overlap((a["boot_low"], a["boot_high"]), (b["boot_low"], b["boot_high"])):
        verdict = "the intervals overlap, so there is no clear difference between the models"
    else:
        verdict = "the intervals do not overlap, so this is a clear difference"
    return f"{brand}: {rate_with_ci(a)} on {model_a} vs {rate_with_ci(b)} on {model_b}; {verdict}."


def plot_mention_rates(summary: pd.DataFrame, path: Path, synthetic: bool) -> None:
    """
    Dot plot of mention rates with 95% bootstrap whiskers; brands down the side, models side by side.

    Args:
        summary (pd.DataFrame): Output of summarize.
        path (Path): Where to save the PNG.
        synthetic (bool): True for dry-run data; the chart then says so in its title.
    """
    models = list(dict.fromkeys(summary["model"]))
    order = summary.groupby("brand")["mention_rate"].mean().sort_values().index.tolist()
    y_of = {brand: i for i, brand in enumerate(order)}  # Highest rate ends up at the top.
    step = 0.32 if len(models) <= 2 else 0.7 / len(models)

    height = 0.48 * len(order) + 2.0
    fig, ax = plt.subplots(figsize=(8, height), facecolor="white")
    for i, model in enumerate(models):
        rows = summary[summary["model"] == model]
        # The first model sits on top within each brand, matching the legend's order.
        y = [y_of[b] - (i - (len(models) - 1) / 2) * step for b in rows["brand"]]
        low_err = (rows["mention_rate"] - rows["boot_low"]).clip(lower=0)
        high_err = (rows["boot_high"] - rows["mention_rate"]).clip(lower=0)
        ax.errorbar(
            rows["mention_rate"], y, xerr=[low_err, high_err],
            fmt=MODEL_MARKERS[i % 4], color=MODEL_COLORS[i % 4], markersize=7,
            markeredgecolor="white", markeredgewidth=1, elinewidth=1.6, capsize=0, label=model,
        )

    ax.set_yticks(range(len(order)), order, color=TEXT_PRIMARY)
    ax.set_xlim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="both", length=0, labelsize=10, colors=TEXT_SECONDARY)
    ax.tick_params(axis="y", colors=TEXT_PRIMARY)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlabel("Share of responses that mention the brand", color=TEXT_SECONDARY)

    # Title, subtitle and legend share one left edge at the top of the figure.
    n = int(summary["n_responses"].iloc[0])
    title = "Brand mention rate by model" + ("  [SYNTHETIC DRY-RUN DATA]" if synthetic else "")
    inch = 1 / height  # One inch, in figure-height units.
    fig.text(0.02, 1 - 0.2 * inch, title, va="top", fontsize=14, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(
        0.02, 1 - 0.55 * inch,
        f"Dot = observed rate over {n} responses per model; line = 95% bootstrap CI, resampling prompts",
        va="top", fontsize=9.5, color=TEXT_SECONDARY,
    )
    fig.legend(
        *ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 1 - 0.8 * inch),
        ncol=len(models), frameon=False, fontsize=10, labelcolor=TEXT_PRIMARY,
        handletextpad=0.3, columnspacing=1.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.1 * inch))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def top_group_lifts(groups: pd.DataFrame, overall: pd.Series, column: str, k: int = 3) -> pd.DataFrame:
    """
    Find the persona/intent x brand pairs where a brand appears most above its overall rate.

    Args:
        groups (pd.DataFrame): Output of rates_by_group.
        overall (pd.Series): brand -> overall mention rate (all models, all prompts).
        column (str): "persona" or "intent".
        k (int): How many pairs to return.

    Returns:
        pd.DataFrame: The top k rows, with an added "lift" column (group rate - overall rate).
    """
    table = groups.assign(lift=groups["mention_rate"] - groups["brand"].map(overall))
    return table.sort_values("lift", ascending=False).head(k)


def write_report(
    summary: pd.DataFrame,
    mentions: pd.DataFrame,
    prompts: pd.DataFrame,
    responses: pd.DataFrame,
    path: Path,
    synthetic: bool,
) -> None:
    """
    Write a short plain-English report with the three main findings.

    Args:
        summary (pd.DataFrame): Output of summarize.
        mentions (pd.DataFrame): Output of build_mention_table.
        prompts (pd.DataFrame): Prompt table (for the persona breakdown).
        responses (pd.DataFrame): Raw responses (for the data description).
        path (Path): Where to save report.md.
        synthetic (bool): True for dry-run data; adds a warning banner.
    """
    models = list(dict.fromkeys(summary["model"]))
    runs = int(responses["run"].max())
    lines = ["# AI search visibility: wireless headphones", ""]
    if synthetic:
        lines += ["> **SYNTHETIC DATA (dry run).** These numbers come from the fake client "
                  "and say nothing about real models. They only show that the pipeline works.", ""]
    first_day, last_day = responses["timestamp"].min()[:10], responses["timestamp"].max()[:10]
    dates = f"on {first_day}" if first_day == last_day else f"from {first_day} to {last_day}"
    lines += [
        f"**Data:** {len(responses)} responses = {responses['prompt_id'].nunique()} prompts x "
        f"{len(models)} models ({', '.join(models)}) x {runs} runs, collected {dates}.",
        "",
        "Rates below are the share of responses that name the brand, with 95% bootstrap "
        "confidence intervals that resample prompts (the 5 runs of a prompt are not independent).",
        "",
        "## Key findings",
        "",
    ]

    # Finding 1: does the model name brands at all, and which ones dominate.
    any_brand = any_brand_summary(mentions).set_index("model")
    named = "; ".join(f"{rate_with_ci(any_brand.loc[m].rename({'rate': 'mention_rate'}))} on {m}" for m in models)
    tops = []
    for model in models:
        best = summary[summary["model"] == model].nlargest(3, "mention_rate")
        tops.append(f"on {model}: " + ", ".join(f"{r.brand} {pct(r.mention_rate)}" for r in best.itertuples()))
    lines += [
        f"1. **How often brands are named at all, and which ones.** Answers that named at least "
        f"one tracked brand: {named}. Most-mentioned brands: {'; '.join(tops)}.",
        "",
    ]

    # Finding 2: the biggest difference between the first two models, judged honestly.
    if len(models) >= 2:
        a, b = models[0], models[1]
        wide = summary.pivot(index="brand", columns="model", values="mention_rate")
        gap_brand = (wide[a] - wide[b]).abs().idxmax()
        clear = [
            brand for brand in wide.index
            if "no clear difference" not in compare_models_for_brand(summary, brand, a, b)
        ]
        lines += [
            f"2. **Biggest gap between models.** {compare_models_for_brand(summary, gap_brand, a, b)} "
            f"Across all {len(wide)} brands, {len(clear)} show a clear difference "
            f"(non-overlapping intervals){': ' + ', '.join(clear) if clear else ''}.",
            "",
        ]

    # Finding 3: run-to-run variation.
    any_flip = any_brand_flip_rate(mentions)
    worst = summary.loc[summary["flip_rate"].idxmax()]
    flip_text = "; ".join(f"{pct(rate)} on {model}" for model, rate in any_flip.items())
    lines += [
        f"3. **One run is not a result.** Asking the same prompt {runs} times changed which brands "
        f"were named: the share of prompts where at least one brand appeared in some runs but not "
        f"others was {flip_text}. The least stable was {worst['brand']} on {worst['model']}, "
        f"which flipped on {pct(worst['flip_rate'])} of prompts.",
        "",
    ]

    # Descriptive breakdown by persona (too few prompts per persona for firm claims).
    overall = mentions.groupby("brand")["mentioned"].mean()
    lifts = top_group_lifts(rates_by_group(mentions, prompts, "persona"), overall, "persona")
    lift_text = "; ".join(
        f"{r.brand} for {r.persona} prompts ({pct(r.mention_rate)} vs {pct(overall[r.brand])} overall, "
        f"{r.n_prompts} prompts)"
        for r in lifts.itertuples()
    )
    lines += [
        "## Descriptive only: personas",
        "",
        f"Largest persona-specific boosts: {lift_text}. Each persona has only 3-4 prompts, "
        "so treat these as hypotheses to test with more prompts, not findings.",
        "",
        "## How to read the intervals",
        "",
        "summary.csv has two intervals per rate. The Wilson interval treats every response as "
        "independent, so it is too narrow when runs of the same prompt agree. The bootstrap "
        "interval resamples whole prompts, so it accounts for that; it is the one used above "
        "and in the chart. Calling a difference \"clear\" only when intervals don't overlap is "
        "deliberately conservative.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    Read command-line options.

    Args:
        argv (list[str] | None): Arguments (None means sys.argv).

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser = argparse.ArgumentParser(description="Analyze saved LLM responses.")
    parser.add_argument("--dry-run", action="store_true", help="Analyze the fake dry-run data.")
    parser.add_argument("--input", type=Path, help="Responses JSONL file.")
    parser.add_argument("--outdir", type=Path, help="Folder for the outputs.")
    parser.add_argument("--prompts", default="prompts.csv", help="Prompt CSV file.")
    parser.add_argument("--brands", default="brands.json", help="Brand JSON file.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples (default 2000).")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap seed (default 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Run the full analysis from the command line.

    Args:
        argv (list[str] | None): Arguments (None means sys.argv).
    """
    args = parse_args(argv)
    default_in, default_out = (
        (Path("data/responses_dry_run.jsonl"), Path("results_dry_run"))
        if args.dry_run
        else (Path("data/responses.jsonl"), Path("results"))
    )
    in_path, outdir = args.input or default_in, args.outdir or default_out
    outdir.mkdir(parents=True, exist_ok=True)

    responses = load_responses(in_path)
    prompts = pd.read_csv(args.prompts)
    mentions = build_mention_table(responses, compile_patterns(load_brands(args.brands)))
    summary = summarize(mentions, n_boot=args.n_boot, seed=args.seed)

    summary.round(4).to_csv(outdir / "summary.csv", index=False)
    for column in ["persona", "intent"]:
        rates_by_group(mentions, prompts, column).round(4).to_csv(outdir / f"by_{column}.csv", index=False)
    plot_mention_rates(summary, outdir / "mention_rates.png", synthetic=args.dry_run)
    write_report(summary, mentions, prompts, responses, outdir / "report.md", synthetic=args.dry_run)
    print(f"Wrote summary.csv, by_persona.csv, by_intent.csv, mention_rates.png and report.md to {outdir}/")


if __name__ == "__main__":
    main()
