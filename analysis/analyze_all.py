"""
Deep analysis: every meaningful cut of the benchmark results.

This is deliberately exhaustive. Sections:

  1.  Overall accuracy per model (leaderboard)
  2.  Accuracy per model x task family (the core summary table)
  3.  Collapse curves: accuracy vs. difficulty, per family, all models overlaid
  4.  Collapse POINT per model x family (first difficulty level below threshold)
  5.  Per-model "difficulty half-life": slope of accuracy decay (linear fit)
  6.  Family ranking: which task family is hardest overall, across all models
  7.  Model-family "spike" detection: is any model unusually good/bad at one
      specific family relative to its own overall average (interaction effect)
  8.  Latency analysis: accuracy vs. speed (is there a speed/accuracy tradeoff)
  9.  Latency vs. difficulty (do models get slower as prompts get harder)
  10. Error/failure-mode breakdown: empty output, error field set, truncated-
      looking output (no parseable answer at all) vs. clean-but-wrong
  11. Output length analysis: does verbosity correlate with correctness
      (proxy for the "preamble eats the token budget" failure mode)
  12. Consistency check: for composition sub-variants (arithmetic vs.
      relational), is one reliably easier than the other, per model
  13. Sub-variant breakdown for counting (letter_count / list_property /
      position_lookup) and composition (arithmetic / relational)
  14. Constraint-count sensitivity in fine detail (per constraint-count,
      not just difficulty_level bucket, since they're the same axis here
      but worth a dedicated view given constraints is the most complex family)
  15. Statistical significance: bootstrap confidence intervals on overall
      accuracy per model, so small differences aren't over-read
  16. Model ranking stability: does the ranking change depending on which
      difficulty levels you include (i.e. is "best model" sensitive to
      how hard the questions are)
  17. Pairwise model agreement: on items both models saw, how often do
      they agree (right-right, wrong-wrong, split) -- flags whether
      failures are correlated (same items are hard for everyone) or
      idiosyncratic (different models fail on different items)
  18. Family x difficulty heatmap per model (all cells at once, dense view)
  19. "Hardest items" report: the specific items that stumped every model
      -- useful for manual inspection / potential item-quality issues
  20. Full raw long-format CSV export for anything not covered above

Usage:
    python3 analyze_all.py --results-dir results --out-dir report
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_all_results(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(results_dir, "*.jsonl")):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"No result files found in {results_dir}. Run run_eval.py first.")
    df = pd.DataFrame(rows)
    df["is_correct"] = df["is_correct"].astype(bool)
    df["raw_output"] = df["raw_output"].fillna("")
    df["output_len_chars"] = df["raw_output"].str.len()
    df["output_len_words"] = df["raw_output"].str.split().apply(len)
    df["had_error"] = df["error"].notna()
    return df


def load_dataset_meta(dataset_path: str) -> pd.DataFrame:
    """Load the original dataset to recover per-item meta (e.g. variant)
    that isn't duplicated into the results files."""
    rows = []
    if not os.path.exists(dataset_path):
        return pd.DataFrame()
    with open(dataset_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["variant"] = df["meta"].apply(lambda m: m.get("variant") if isinstance(m, dict) else None)
    return df[["item_id", "variant"]]


# ---------------------------------------------------------------------------
# Section helpers
# ---------------------------------------------------------------------------

def section(title: str):
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def save_csv(df: pd.DataFrame, out_dir: str, name: str):
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=(df.index.name is not None or not isinstance(df.index, pd.RangeIndex)))
    print(f"  wrote {path}")


# ---------------------------------------------------------------------------
# 1-2. Leaderboard + summary table
# ---------------------------------------------------------------------------

def overall_leaderboard(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    section("1. OVERALL LEADERBOARD (accuracy across all task families)")
    lb = df.groupby("model")["is_correct"].agg(["mean", "count"]).rename(
        columns={"mean": "accuracy", "count": "n_items"}
    ).sort_values("accuracy", ascending=False)
    lb["accuracy"] = lb["accuracy"].round(4)
    print(lb.to_string())
    save_csv(lb, out_dir, "01_overall_leaderboard.csv")
    return lb


def family_summary_table(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    section("2. ACCURACY: model x task family")
    tbl = df.groupby(["model", "task_family"])["is_correct"].mean().unstack("task_family").round(4)
    tbl["overall"] = df.groupby("model")["is_correct"].mean().round(4)
    tbl = tbl.sort_values("overall", ascending=False)
    print(tbl.to_string())
    save_csv(tbl, out_dir, "02_family_summary_table.csv")
    return tbl


# ---------------------------------------------------------------------------
# 3-4. Collapse curves + collapse points
# ---------------------------------------------------------------------------

def collapse_curves(df: pd.DataFrame, out_dir: str):
    section("3. COLLAPSE CURVES (plots)")
    families = sorted(df["task_family"].unique())
    models = sorted(df["model"].unique())

    for family in families:
        sub = df[df["task_family"] == family]
        curve = sub.groupby(["model", "difficulty_level"])["is_correct"].mean().unstack("model")

        plt.figure(figsize=(9, 5.5))
        for model in models:
            if model in curve.columns:
                plt.plot(curve.index, curve[model], marker="o", label=model, linewidth=1.6, markersize=4)
        plt.title(f"Accuracy vs. difficulty -- {family}")
        plt.xlabel("Difficulty level")
        plt.ylabel("Accuracy")
        plt.ylim(-0.02, 1.02)
        plt.axhline(0.5, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
        plt.legend(fontsize=7, loc="upper right", ncol=2)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"03_collapse_{family}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"  wrote {out_path}")


def collapse_points(df: pd.DataFrame, out_dir: str, threshold: float = 0.5) -> pd.DataFrame:
    section(f"4. COLLAPSE POINTS (first difficulty level with accuracy < {threshold:.0%})")
    rows = []
    for (model, family), sub in df.groupby(["model", "task_family"]):
        curve = sub.groupby("difficulty_level")["is_correct"].mean().sort_index()
        collapse_level = None
        for level, acc in curve.items():
            if acc < threshold:
                collapse_level = level
                break
        rows.append({
            "model": model,
            "task_family": family,
            "collapse_level": collapse_level if collapse_level is not None else f">{curve.index.max()}",
            "acc_at_easiest": round(curve.iloc[0], 3),
            "acc_at_hardest": round(curve.iloc[-1], 3),
            "total_drop": round(curve.iloc[0] - curve.iloc[-1], 3),
        })
    out = pd.DataFrame(rows).sort_values(["task_family", "model"])
    print(out.to_string(index=False))
    save_csv(out, out_dir, "04_collapse_points.csv")
    return out


# ---------------------------------------------------------------------------
# 5. Decay slope (linear fit of accuracy vs. difficulty)
# ---------------------------------------------------------------------------

def decay_slopes(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    section("5. DECAY SLOPE (linear fit: accuracy ~ difficulty_level, per model x family)")
    print("  More negative slope = collapses faster per unit of difficulty.\n")
    rows = []
    for (model, family), sub in df.groupby(["model", "task_family"]):
        curve = sub.groupby("difficulty_level")["is_correct"].mean().sort_index()
        if len(curve) >= 2:
            slope, intercept = np.polyfit(curve.index.values, curve.values, 1)
        else:
            slope, intercept = np.nan, np.nan
        rows.append({
            "model": model, "task_family": family,
            "slope_per_level": round(slope, 4),
            "intercept": round(intercept, 4),
        })
    out = pd.DataFrame(rows).sort_values(["task_family", "slope_per_level"])
    print(out.to_string(index=False))
    save_csv(out, out_dir, "05_decay_slopes.csv")
    return out


# ---------------------------------------------------------------------------
# 6. Family difficulty ranking (hardest family overall)
# ---------------------------------------------------------------------------

def family_ranking(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    section("6. TASK FAMILY DIFFICULTY RANKING (avg accuracy across all models)")
    rank = df.groupby("task_family")["is_correct"].agg(["mean", "std", "count"]).rename(
        columns={"mean": "avg_accuracy", "std": "std_accuracy", "count": "n"}
    ).sort_values("avg_accuracy")
    rank["avg_accuracy"] = rank["avg_accuracy"].round(4)
    rank["std_accuracy"] = rank["std_accuracy"].round(4)
    print(rank.to_string())
    print("\n  (lowest avg_accuracy = hardest family across the whole model lineup)")
    save_csv(rank, out_dir, "06_family_difficulty_ranking.csv")
    return rank


# ---------------------------------------------------------------------------
# 7. Model-family interaction / "spike" detection
# ---------------------------------------------------------------------------

def spike_detection(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    section("7. MODEL x FAMILY INTERACTION (relative strength/weakness vs. own average)")
    print("  Positive = model does BETTER at this family than its own overall avg.")
    print("  Negative = model does WORSE at this family than its own overall avg.\n")

    model_avg = df.groupby("model")["is_correct"].mean()
    fam_acc = df.groupby(["model", "task_family"])["is_correct"].mean().unstack("task_family")
    relative = fam_acc.sub(model_avg, axis=0).round(4)
    print(relative.to_string())
    save_csv(relative, out_dir, "07_model_family_interaction.csv")

    # flag the single biggest spike (pos or neg) per model
    flags = []
    for model in relative.index:
        row = relative.loc[model].dropna()
        if row.empty:
            continue
        best_family = row.idxmax()
        worst_family = row.idxmin()
        flags.append({
            "model": model,
            "relative_strength_family": best_family,
            "relative_strength_delta": round(row[best_family], 4),
            "relative_weakness_family": worst_family,
            "relative_weakness_delta": round(row[worst_family], 4),
        })
    flags_df = pd.DataFrame(flags)
    print("\n  Biggest relative spike per model:")
    print(flags_df.to_string(index=False))
    save_csv(flags_df, out_dir, "07b_biggest_spikes_per_model.csv")
    return relative


# ---------------------------------------------------------------------------
# 8-9. Latency analysis
# ---------------------------------------------------------------------------

def latency_analysis(df: pd.DataFrame, out_dir: str):
    section("8. LATENCY vs. ACCURACY (speed/accuracy tradeoff)")
    valid = df[df["latency_s"].notna()]
    if valid.empty:
        print("  No latency data available (all null) -- skipping.")
        return

    per_model = valid.groupby("model").agg(
        accuracy=("is_correct", "mean"),
        avg_latency_s=("latency_s", "mean"),
        median_latency_s=("latency_s", "median"),
        p95_latency_s=("latency_s", lambda x: x.quantile(0.95)),
    ).round(4).sort_values("avg_latency_s")
    print(per_model.to_string())
    save_csv(per_model, out_dir, "08_latency_vs_accuracy.csv")

    plt.figure(figsize=(7, 5.5))
    plt.scatter(per_model["avg_latency_s"], per_model["accuracy"])
    for model, row in per_model.iterrows():
        plt.annotate(model, (row["avg_latency_s"], row["accuracy"]), fontsize=7,
                     xytext=(4, 4), textcoords="offset points")
    plt.xlabel("Avg latency per item (s)")
    plt.ylabel("Overall accuracy")
    plt.title("Speed vs. accuracy tradeoff")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "08_latency_vs_accuracy.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  wrote {out_path}")

    section("9. LATENCY vs. DIFFICULTY (do models get slower on harder items?)")
    lat_curve = valid.groupby(["model", "difficulty_level"])["latency_s"].mean().unstack("model")
    print(lat_curve.round(3).to_string())
    save_csv(lat_curve, out_dir, "09_latency_vs_difficulty.csv")

    plt.figure(figsize=(9, 5.5))
    for model in lat_curve.columns:
        plt.plot(lat_curve.index, lat_curve[model], marker="o", label=model, linewidth=1.4, markersize=4)
    plt.xlabel("Difficulty level")
    plt.ylabel("Avg latency (s)")
    plt.title("Latency vs. difficulty, per model")
    plt.legend(fontsize=7, ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "09_latency_vs_difficulty.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  wrote {out_path}")


# ---------------------------------------------------------------------------
# 10. Failure mode breakdown
# ---------------------------------------------------------------------------

def classify_failure_mode(row) -> str:
    if row["had_error"]:
        return "api_error"
    if row["is_correct"]:
        return "correct"
    out = row["raw_output"].strip()
    if out == "":
        return "empty_output"
    # crude "looks truncated / preamble-only" heuristic: no digit AND no
    # plausible short-answer shape, but has generic filler openers
    filler_starts = ("sure", "yes,", "answer:", "okay", "here's", "certainly", "let me")
    lower = out.lower()
    starts_filler = lower.startswith(filler_starts)
    has_digit = bool(re.search(r"\d", out))
    is_short = len(out.split()) <= 3
    if starts_filler and not is_short:
        return "preamble_no_answer"
    if is_short:
        return "clean_wrong_answer"
    return "verbose_wrong_answer"


def failure_mode_breakdown(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    section("10. FAILURE MODE BREAKDOWN")
    print("  Categories: correct / api_error / empty_output / preamble_no_answer")
    print("              (filler opener, never reaches an answer)")
    print("              / clean_wrong_answer (short, wrong) / verbose_wrong_answer\n")

    df = df.copy()
    df["failure_mode"] = df.apply(classify_failure_mode, axis=1)

    tbl = df.groupby(["model", "failure_mode"]).size().unstack("failure_mode", fill_value=0)
    # order columns sensibly if present
    preferred = ["correct", "clean_wrong_answer", "verbose_wrong_answer",
                 "preamble_no_answer", "empty_output", "api_error"]
    cols = [c for c in preferred if c in tbl.columns] + [c for c in tbl.columns if c not in preferred]
    tbl = tbl[cols]
    print(tbl.to_string())
    save_csv(tbl, out_dir, "10_failure_mode_breakdown.csv")

    # as percentages too
    pct = tbl.div(tbl.sum(axis=1), axis=0).round(3)
    print("\n  As proportions:")
    print(pct.to_string())
    save_csv(pct, out_dir, "10b_failure_mode_breakdown_pct.csv")

    return df  # return with failure_mode column attached for reuse downstream


# ---------------------------------------------------------------------------
# 11. Output length vs. correctness
# ---------------------------------------------------------------------------

def output_length_analysis(df: pd.DataFrame, out_dir: str):
    section("11. OUTPUT LENGTH vs. CORRECTNESS")
    print("  (proxy check for the 'preamble eats the token budget' failure mode)\n")

    tbl = df.groupby(["model", "is_correct"])["output_len_words"].mean().unstack("is_correct")
    tbl.columns = ["avg_words_when_wrong", "avg_words_when_correct"]
    tbl["diff"] = (tbl["avg_words_when_wrong"] - tbl["avg_words_when_correct"]).round(3)
    tbl = tbl.round(3).sort_values("diff", ascending=False)
    print(tbl.to_string())
    print("\n  Positive diff = wrong answers tend to be WORDIER than correct ones")
    print("  (consistent with the preamble/truncation failure mode).")
    save_csv(tbl, out_dir, "11_output_length_vs_correctness.csv")


# ---------------------------------------------------------------------------
# 12-13. Sub-variant breakdowns
# ---------------------------------------------------------------------------

def subvariant_breakdown(df: pd.DataFrame, meta: pd.DataFrame, out_dir: str):
    section("12-13. SUB-VARIANT BREAKDOWN (composition: arithmetic vs relational; "
            "counting: letter_count / list_property / position_lookup)")

    if meta.empty:
        print("  Dataset file not found -- cannot recover variant info, skipping.")
        return

    merged = df.merge(meta, on="item_id", how="left")
    sub = merged[merged["variant"].notna()]
    if sub.empty:
        print("  No variant metadata matched -- skipping.")
        return

    tbl = sub.groupby(["model", "task_family", "variant"])["is_correct"].mean().unstack("variant").round(4)
    print(tbl.to_string())
    save_csv(tbl, out_dir, "12_13_subvariant_breakdown.csv")


# ---------------------------------------------------------------------------
# 14. Constraint-count fine-grained view
# ---------------------------------------------------------------------------

def constraint_fine_detail(df: pd.DataFrame, out_dir: str):
    section("14. CONSTRAINT-COUNT SENSITIVITY (fine detail, constraints family only)")
    sub = df[df["task_family"] == "constraints"]
    if sub.empty:
        print("  No constraints-family data found -- skipping.")
        return
    tbl = sub.groupby(["model", "difficulty_level"])["is_correct"].mean().unstack("difficulty_level").round(3)
    print(tbl.to_string())
    save_csv(tbl, out_dir, "14_constraint_count_detail.csv")

    plt.figure(figsize=(9, 5.5))
    for model in tbl.index:
        plt.plot(tbl.columns, tbl.loc[model], marker="o", label=model, linewidth=1.4, markersize=4)
    plt.xlabel("Number of simultaneous constraints")
    plt.ylabel("Accuracy (all constraints must pass)")
    plt.title("Instruction-following compliance vs. constraint count")
    plt.legend(fontsize=7, ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "14_constraint_count_detail.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  wrote {out_path}")


# ---------------------------------------------------------------------------
# 15. Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(df: pd.DataFrame, out_dir: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    section("15. BOOTSTRAP 95% CONFIDENCE INTERVALS (overall accuracy per model)")
    rng = np.random.default_rng(seed)
    rows = []
    for model, sub in df.groupby("model"):
        vals = sub["is_correct"].values.astype(float)
        n = len(vals)
        boots = rng.choice(vals, size=(n_boot, n), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({
            "model": model, "accuracy": round(vals.mean(), 4),
            "ci_lower": round(lo, 4), "ci_upper": round(hi, 4),
            "ci_width": round(hi - lo, 4), "n": n,
        })
    out = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    print(out.to_string(index=False))
    print("\n  Models whose CIs don't overlap can be considered reliably different;")
    print("  overlapping CIs mean the accuracy gap could be noise at this sample size.")
    save_csv(out, out_dir, "15_bootstrap_confidence_intervals.csv")
    return out


# ---------------------------------------------------------------------------
# 16. Ranking stability across difficulty subsets
# ---------------------------------------------------------------------------

def ranking_stability(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    section("16. RANKING STABILITY (easy-only vs. hard-only subsets)")
    print("  Does 'best model' change depending on how hard the questions are?\n")

    # define easy = bottom half of difficulty levels per family, hard = top half
    def tag_half(g):
        levels = sorted(g["difficulty_level"].unique())
        mid = levels[len(levels) // 2]
        g = g.copy()
        g["half"] = np.where(g["difficulty_level"] < mid, "easy_half", "hard_half")
        return g

    tagged = df.groupby("task_family", group_keys=False).apply(tag_half)
    rank = tagged.groupby(["half", "model"])["is_correct"].mean().unstack("half").round(4)
    if "easy_half" in rank.columns:
        rank = rank.sort_values("easy_half", ascending=False)
    rank["rank_easy"] = rank.get("easy_half", pd.Series(dtype=float)).rank(ascending=False)
    rank["rank_hard"] = rank.get("hard_half", pd.Series(dtype=float)).rank(ascending=False)
    rank["rank_shift"] = (rank["rank_easy"] - rank["rank_hard"]).round(1)
    print(rank.to_string())
    print("\n  Large |rank_shift| = model's relative standing changes a lot between easy/hard items.")
    save_csv(rank, out_dir, "16_ranking_stability.csv")
    return rank


# ---------------------------------------------------------------------------
# 17. Pairwise model agreement
# ---------------------------------------------------------------------------

def pairwise_agreement(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    section("17. PAIRWISE MODEL AGREEMENT (on shared items)")
    print("  High agreement = models fail on the SAME items (item difficulty is intrinsic).")
    print("  Low agreement = failures are idiosyncratic per model.\n")

    pivot = df.pivot_table(index="item_id", columns="model", values="is_correct", aggfunc="first")
    models = sorted(pivot.columns)
    rows = []
    for m1, m2 in combinations(models, 2):
        both = pivot[[m1, m2]].dropna()
        if both.empty:
            continue
        agree = (both[m1] == both[m2]).mean()
        both_right = ((both[m1]) & (both[m2])).mean()
        both_wrong = ((~both[m1]) & (~both[m2])).mean()
        rows.append({
            "model_a": m1, "model_b": m2,
            "agreement_rate": round(agree, 4),
            "both_correct_rate": round(both_right, 4),
            "both_wrong_rate": round(both_wrong, 4),
            "n_shared_items": len(both),
        })
    out = pd.DataFrame(rows).sort_values("agreement_rate", ascending=False)
    print(out.to_string(index=False))
    save_csv(out, out_dir, "17_pairwise_model_agreement.csv")
    return out


# ---------------------------------------------------------------------------
# 18. Family x difficulty heatmap per model
# ---------------------------------------------------------------------------

def heatmaps(df: pd.DataFrame, out_dir: str):
    section("18. FAMILY x DIFFICULTY HEATMAPS (one per model)")
    models = sorted(df["model"].unique())
    families = sorted(df["task_family"].unique())

    n = len(models)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for idx, model in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[df["model"] == model]
        pivot = sub.groupby(["task_family", "difficulty_level"])["is_correct"].mean().unstack("difficulty_level")
        pivot = pivot.reindex(families)
        im = ax.imshow(pivot.values, aspect="auto", vmin=0, vmax=1, cmap="RdYlGn")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, fontsize=7)
        ax.set_title(model, fontsize=9)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6)

    # hide unused axes
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle("Accuracy heatmap: task family x difficulty level, per model", fontsize=12)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "18_heatmaps_per_model.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


# ---------------------------------------------------------------------------
# 19. Hardest items (stump every model)
# ---------------------------------------------------------------------------

def hardest_items(df: pd.DataFrame, out_dir: str, top_n: int = 30) -> pd.DataFrame:
    section(f"19. HARDEST ITEMS (top {top_n} items with lowest accuracy across all models)")
    tbl = df.groupby("item_id").agg(
        task_family=("task_family", "first"),
        difficulty_level=("difficulty_level", "first"),
        prompt=("prompt", "first"),
        expected=("expected", "first"),
        accuracy=("is_correct", "mean"),
        n_models=("model", "nunique"),
    ).sort_values("accuracy")
    hardest = tbl[tbl["n_models"] >= max(2, tbl["n_models"].max() - 1)].head(top_n)
    print(hardest[["task_family", "difficulty_level", "accuracy", "n_models"]].to_string())
    save_csv(hardest, out_dir, "19_hardest_items.csv")
    return hardest


# ---------------------------------------------------------------------------
# 20. Full raw export
# ---------------------------------------------------------------------------

def full_export(df: pd.DataFrame, out_dir: str):
    section("20. FULL LONG-FORMAT EXPORT")
    agg = (
        df.groupby(["model", "task_family", "difficulty_level"])["is_correct"]
        .agg(["mean", "count"]).reset_index()
        .rename(columns={"mean": "accuracy", "count": "n"})
    )
    save_csv(agg, out_dir, "20_full_curve_data.csv")
    save_csv(df, out_dir, "20b_all_raw_results.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Exhaustive analysis of SLM benchmark results")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--dataset", type=str, default="data/benchmark.jsonl")
    parser.add_argument("--out-dir", type=str, default="report")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_all_results(args.results_dir)
    meta = load_dataset_meta(args.dataset)

    print(f"Loaded {len(df)} result records | {df['model'].nunique()} models | "
          f"{df['task_family'].nunique()} task families")

    overall_leaderboard(df, args.out_dir)
    family_summary_table(df, args.out_dir)
    collapse_curves(df, args.out_dir)
    collapse_points(df, args.out_dir, threshold=args.threshold)
    decay_slopes(df, args.out_dir)
    family_ranking(df, args.out_dir)
    spike_detection(df, args.out_dir)
    latency_analysis(df, args.out_dir)
    df_with_modes = failure_mode_breakdown(df, args.out_dir)
    output_length_analysis(df, args.out_dir)
    subvariant_breakdown(df, meta, args.out_dir)
    constraint_fine_detail(df, args.out_dir)
    bootstrap_ci(df, args.out_dir)
    ranking_stability(df, args.out_dir)
    pairwise_agreement(df, args.out_dir)
    heatmaps(df, args.out_dir)
    hardest_items(df, args.out_dir)
    full_export(df_with_modes, args.out_dir)

    section("DONE")
    print(f"All outputs written to {args.out_dir}/")
    print("See the numbered CSV/PNG files for each analysis section (01-20).")


if __name__ == "__main__":
    main()
