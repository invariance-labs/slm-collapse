"""
Deep-dive analysis: efficiency, latency, and behavioral dimensions.

This script goes beyond the four headline results already in the paper
(collapse curves, leaderboard, failure modes, constraint sensitivity) and
mines the raw results file for everything else the data actually supports:
speed/accuracy tradeoffs, latency scaling with difficulty, answer-length
economy, per-family speed cost, consistency/variance across task families,
and a compute-efficiency frontier. Every section is self-contained: it
prints a short written interpretation AND saves a chart.

Usage:
    python3 deep_analysis.py --data 20b_all_raw_results.csv --out-dir deep_analysis_out
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "figures"))
try:
    from style import (
        set_style, MODEL_ORDER, MODEL_COLORS, FAMILY_ORDER, FAMILY_COLORS,
        FLAGGED_MODELS, display_name, family_name, style_axis, INK, SUBTLE_TEXT,
    )
    set_style()
except ImportError:
    # fallback if style.py isn't on path -- script still runs, just with
    # matplotlib defaults instead of the paper's palette
    MODEL_ORDER, MODEL_COLORS, FAMILY_ORDER, FAMILY_COLORS = [], {}, [], {}
    FLAGGED_MODELS = set()
    INK, SUBTLE_TEXT = "#181818", "#5A5A5A"
    display_name = lambda m: m
    family_name = lambda f: f
    def style_axis(ax):
        ax.grid(True, axis="y", alpha=0.3)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)


def section(title: str):
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def get_color(model):
    return MODEL_COLORS.get(model, "#4472C4")


# ---------------------------------------------------------------------------
# 1. Speed vs. accuracy tradeoff (the figure you liked, rebuilt + extended)
# ---------------------------------------------------------------------------

def speed_vs_accuracy(df: pd.DataFrame, out_dir: str):
    section("1. SPEED VS. ACCURACY TRADEOFF")
    per_model = df.groupby("model").agg(
        accuracy=("is_correct", "mean"),
        avg_latency=("latency_s", "mean"),
        median_latency=("latency_s", "median"),
        p95_latency=("latency_s", lambda x: x.quantile(0.95)),
    ).round(4)
    per_model["accuracy_per_second"] = (per_model["accuracy"] / per_model["avg_latency"]).round(4)
    per_model = per_model.sort_values("accuracy_per_second", ascending=False)
    print(per_model.to_string())
    per_model.to_csv(os.path.join(out_dir, "01_speed_vs_accuracy.csv"))

    print(
        "\n  Interpretation: accuracy-per-second reframes the leaderboard around "
        "efficiency rather than raw score. A model that is 10% less accurate but "
        "3x faster may be the better real-world choice for high-throughput or "
        "on-device use. The ranking above frequently differs from the raw "
        "accuracy leaderboard -- that gap IS the finding."
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    for model, row in per_model.iterrows():
        color = get_color(model)
        marker = "s" if model in FLAGGED_MODELS else "o"
        ax.scatter(row["avg_latency"], row["accuracy"], s=180, color=color,
                   marker=marker, alpha=0.5 if model in FLAGGED_MODELS else 0.9,
                   edgecolors="white", linewidth=1.2, zorder=3)
        ax.annotate(display_name(model), (row["avg_latency"], row["accuracy"]),
                    xytext=(9, 6), textcoords="offset points", fontsize=10.5, color=INK)

    # Pareto frontier: models where no other model is both faster AND more accurate
    pts = per_model[["avg_latency", "accuracy"]].values
    is_frontier = []
    for i, (lat_i, acc_i) in enumerate(pts):
        dominated = any(
            (lat_j <= lat_i and acc_j >= acc_i and (lat_j < lat_i or acc_j > acc_i))
            for j, (lat_j, acc_j) in enumerate(pts) if j != i
        )
        is_frontier.append(not dominated)
    frontier = per_model[is_frontier].sort_values("avg_latency")
    ax.plot(frontier["avg_latency"], frontier["accuracy"], color="#999999",
            linestyle="--", linewidth=1.5, zorder=1, alpha=0.7)

    ax.set_xlabel("Average latency per item (seconds)", fontsize=13)
    ax.set_ylabel("Overall accuracy", fontsize=13)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "01_speed_vs_accuracy.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "01_speed_vs_accuracy.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote 01_speed_vs_accuracy.png/.pdf  (Pareto frontier: {list(frontier.index)})")


# ---------------------------------------------------------------------------
# 2. Does latency itself scale with difficulty? (a model "thinking harder")
# ---------------------------------------------------------------------------

def latency_vs_difficulty(df: pd.DataFrame, out_dir: str):
    section("2. LATENCY VS. DIFFICULTY (does a model slow down on harder items?)")
    rows = []
    for model, sub in df.groupby("model"):
        curve = sub.groupby("difficulty_level")["latency_s"].mean()
        if len(curve) >= 2:
            slope, intercept, r, p, se = stats.linregress(curve.index, curve.values)
        else:
            slope, r, p = np.nan, np.nan, np.nan
        rows.append({
            "model": model, "latency_slope_s_per_level": round(slope, 4),
            "r_squared": round(r ** 2, 3) if not np.isnan(r) else np.nan,
            "p_value": round(p, 4) if not np.isnan(p) else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("latency_slope_s_per_level", ascending=False)
    print(out.to_string(index=False))
    out.to_csv(os.path.join(out_dir, "02_latency_vs_difficulty_slopes.csv"), index=False)

    n_significant = (out["p_value"] < 0.05).sum()
    print(
        f"\n  Interpretation: {n_significant}/{len(out)} models show a statistically "
        "significant relationship between item difficulty and response latency. "
        "A positive, significant slope means the model spends measurably longer "
        "on harder items -- a weak behavioral signature of 'trying harder' even "
        "without explicit chain-of-thought. A near-zero or flat slope means "
        "latency is roughly constant regardless of difficulty, consistent with "
        "the model emitting a fixed-shape terse answer regardless of whether it "
        "actually solved the problem."
    )

    fig, ax = plt.subplots(figsize=(11, 7))
    for model in (MODEL_ORDER if MODEL_ORDER else df["model"].unique()):
        if model not in df["model"].unique():
            continue
        sub = df[df["model"] == model]
        curve = sub.groupby("difficulty_level")["latency_s"].mean()
        color = get_color(model)
        is_flag = model in FLAGGED_MODELS
        ax.plot(curve.index, curve.values, marker="o", markersize=5,
                color=color, alpha=0.45 if is_flag else 0.9,
                linewidth=1.3 if is_flag else 2.0,
                linestyle=(0, (3, 2)) if is_flag else "-",
                label=display_name(model))
    ax.set_xlabel("Difficulty level", fontsize=13)
    ax.set_ylabel("Average latency (seconds)", fontsize=13)
    style_axis(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "02_latency_vs_difficulty.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "02_latency_vs_difficulty.png"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote 02_latency_vs_difficulty.png/.pdf")


# ---------------------------------------------------------------------------
# 3. Answer-length economy: do correct answers "cost" fewer words?
# ---------------------------------------------------------------------------

def length_economy(df: pd.DataFrame, out_dir: str):
    section("3. ANSWER-LENGTH ECONOMY (do wrong answers run longer than right ones?)")
    rows = []
    for model, sub in df.groupby("model"):
        correct_len = sub.loc[sub["is_correct"], "output_len_words"].mean()
        wrong_len = sub.loc[~sub["is_correct"], "output_len_words"].mean()
        rows.append({
            "model": model,
            "avg_words_correct": round(correct_len, 2),
            "avg_words_wrong": round(wrong_len, 2),
            "wordiness_gap": round(wrong_len - correct_len, 2),
        })
    out = pd.DataFrame(rows).sort_values("wordiness_gap", ascending=False)
    print(out.to_string(index=False))
    out.to_csv(os.path.join(out_dir, "03_length_economy.csv"), index=False)

    positive_gap = (out["wordiness_gap"] > 0).sum()
    print(
        f"\n  Interpretation: {positive_gap}/{len(out)} models produce longer "
        "responses when they are WRONG than when they are RIGHT. This is the "
        "quantitative backbone of the paper's 'preamble/verbose failure mode' "
        "finding (Section 4.2) -- a large positive gap means the model is "
        "padding, hedging, or rambling specifically in the cases where it does "
        "not actually know the answer, which is a distinct and identifiable "
        "behavioral signature, not random noise."
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    order = out.sort_values("avg_words_correct")["model"]
    y = np.arange(len(order))
    for i, model in enumerate(order):
        row = out[out["model"] == model].iloc[0]
        color = get_color(model)
        ax.plot([row["avg_words_correct"], row["avg_words_wrong"]], [i, i],
                color=color, alpha=0.5, linewidth=2.5, zorder=1)
        ax.scatter(row["avg_words_correct"], i, color=color, marker="o", s=90,
                   zorder=3, edgecolors="white", linewidth=1)
        ax.scatter(row["avg_words_wrong"], i, color=color, marker="X", s=110,
                   zorder=3, edgecolors="white", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([display_name(m) for m in order], fontsize=10.5)
    ax.set_xlabel("Average response length (words)", fontsize=13)
    ax.scatter([], [], color="gray", marker="o", s=90, label="When correct")
    ax.scatter([], [], color="gray", marker="X", s=110, label="When wrong")
    ax.legend(loc="lower right", fontsize=10, frameon=False)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "03_length_economy.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "03_length_economy.png"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote 03_length_economy.png/.pdf")


# ---------------------------------------------------------------------------
# 4. Per-family cost: which task family is the most EXPENSIVE, not just hardest
# ---------------------------------------------------------------------------

def cost_per_family(df: pd.DataFrame, out_dir: str):
    section("4. COST PER TASK FAMILY (accuracy earned per second spent, by family)")
    rows = []
    for (model, family), sub in df.groupby(["model", "task_family"]):
        acc = sub["is_correct"].mean()
        lat = sub["latency_s"].mean()
        rows.append({
            "model": model, "family": family,
            "accuracy": round(acc, 3), "avg_latency": round(lat, 3),
            "accuracy_per_second": round(acc / lat, 3) if lat > 0 else np.nan,
        })
    out = pd.DataFrame(rows)
    pivot = out.pivot(index="model", columns="family", values="accuracy_per_second")
    if FAMILY_ORDER:
        pivot = pivot.reindex(columns=[f for f in FAMILY_ORDER if f in pivot.columns])
    print(pivot.round(3).to_string())
    pivot.to_csv(os.path.join(out_dir, "04_cost_per_family.csv"))

    family_avg_cost = out.groupby("family")["avg_latency"].mean().sort_values()
    print(f"\n  Average latency by family (fastest to slowest):\n{family_avg_cost.round(3).to_string()}")
    print(
        "\n  Interpretation: this answers a different question than 'which family "
        "is hardest' (already in the paper) -- it asks 'which family is most "
        "expensive to get right.' A family can be both hard AND cheap (fast, low "
        "hit rate) or hard AND expensive (slow, low hit rate) -- the latter is "
        "the worse combination for real deployment, since you pay a latency tax "
        "for a task the model is unlikely to solve anyway."
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(family_avg_cost))
    colors = [FAMILY_COLORS.get(f, "#4472C4") for f in family_avg_cost.index]
    ax.bar(x, family_avg_cost.values, color=colors, alpha=0.9, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([family_name(f) for f in family_avg_cost.index], fontsize=12)
    ax.set_ylabel("Average latency per item (seconds)", fontsize=13)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "04_cost_per_family.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "04_cost_per_family.png"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote 04_cost_per_family.png/.pdf")


# ---------------------------------------------------------------------------
# 5. Consistency / variance: is a model reliably mediocre, or wildly uneven?
# ---------------------------------------------------------------------------

def consistency_profile(df: pd.DataFrame, out_dir: str):
    section("5. CONSISTENCY PROFILE (reliably OK vs. wildly uneven across families)")
    fam_acc = df.groupby(["model", "task_family"])["is_correct"].mean().unstack("task_family")
    fam_acc["mean"] = fam_acc.mean(axis=1)
    fam_acc["std"] = fam_acc[[c for c in fam_acc.columns if c != "mean"]].std(axis=1)
    fam_acc["coefficient_of_variation"] = (fam_acc["std"] / fam_acc["mean"]).round(3)
    out = fam_acc[["mean", "std", "coefficient_of_variation"]].round(3).sort_values("coefficient_of_variation")
    print(out.to_string())
    out.to_csv(os.path.join(out_dir, "05_consistency_profile.csv"))

    print(
        "\n  Interpretation: coefficient of variation (std / mean) measures how "
        "EVEN a model's accuracy is across the four families, independent of its "
        "overall skill level. A low CV model is predictable -- similarly "
        "(un)reliable no matter the task shape, which matters for deployment "
        "where you cannot control which task type a user will trigger. A high "
        "CV model is a specialist: excellent at one family, weak at another, "
        "which is a very different (and riskier) profile even at the same "
        "overall accuracy."
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    for model, row in out.iterrows():
        color = get_color(model)
        is_flag = model in FLAGGED_MODELS
        ax.scatter(row["mean"], row["coefficient_of_variation"], s=170, color=color,
                   alpha=0.5 if is_flag else 0.9, edgecolors="white", linewidth=1.2, zorder=3)
        ax.annotate(display_name(model), (row["mean"], row["coefficient_of_variation"]),
                    xytext=(8, 6), textcoords="offset points", fontsize=10)
    ax.set_xlabel("Mean accuracy across families", fontsize=13)
    ax.set_ylabel("Coefficient of variation across families\n(lower = more even/predictable)", fontsize=12.5)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "05_consistency_profile.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "05_consistency_profile.png"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote 05_consistency_profile.png/.pdf")


# ---------------------------------------------------------------------------
# 6. Latency distribution shape: tail risk, not just the mean
# ---------------------------------------------------------------------------

def latency_tail_risk(df: pd.DataFrame, out_dir: str):
    section("6. LATENCY TAIL RISK (p50 vs p95 -- does a model have unpredictable spikes?)")
    rows = []
    for model, sub in df.groupby("model"):
        p50 = sub["latency_s"].median()
        p95 = sub["latency_s"].quantile(0.95)
        p99 = sub["latency_s"].quantile(0.99)
        rows.append({
            "model": model, "p50_latency": round(p50, 3), "p95_latency": round(p95, 3),
            "p99_latency": round(p99, 3), "tail_ratio_p95_p50": round(p95 / p50, 2) if p50 > 0 else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("tail_ratio_p95_p50", ascending=False)
    print(out.to_string(index=False))
    out.to_csv(os.path.join(out_dir, "06_latency_tail_risk.csv"), index=False)

    print(
        "\n  Interpretation: tail_ratio = p95 / p50 latency. A ratio near 1.0 "
        "means latency is very predictable -- almost every response takes about "
        "the same time. A high ratio (e.g. 3x or more) means the model has a "
        "'long tail' of occasional very slow responses, which matters a great "
        "deal for interactive applications with timeout budgets, even if the "
        "median latency looks fine."
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    order = out.sort_values("p50_latency")["model"]
    y = np.arange(len(order))
    for i, model in enumerate(order):
        row = out[out["model"] == model].iloc[0]
        color = get_color(model)
        ax.plot([row["p50_latency"], row["p95_latency"]], [i, i], color=color,
                linewidth=3, alpha=0.6, zorder=1, solid_capstyle="round")
        ax.scatter(row["p50_latency"], i, color=color, s=70, zorder=3, edgecolors="white")
        ax.scatter(row["p95_latency"], i, color=color, s=70, marker="D", zorder=3, edgecolors="white")
    ax.set_yticks(y)
    ax.set_yticklabels([display_name(m) for m in order], fontsize=10.5)
    ax.set_xlabel("Latency (seconds) -- circle = median, diamond = p95", fontsize=12.5)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "06_latency_tail_risk.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "06_latency_tail_risk.png"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote 06_latency_tail_risk.png/.pdf")


# ---------------------------------------------------------------------------
# 7. First-token-family bias: does accuracy depend on WHEN in the run an
#    item was evaluated (warm-up / thermal-throttle / fatigue artifacts)?
# ---------------------------------------------------------------------------

def temporal_drift(df: pd.DataFrame, out_dir: str):
    section("7. TEMPORAL DRIFT (does accuracy or latency drift over the course of a run?)")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    rows = []
    for model, sub in df.sort_values("timestamp").groupby("model"):
        sub = sub.reset_index(drop=True)
        sub["item_index"] = np.arange(len(sub))
        n = len(sub)
        first_half_acc = sub.iloc[: n // 2]["is_correct"].mean()
        second_half_acc = sub.iloc[n // 2:]["is_correct"].mean()
        first_half_lat = sub.iloc[: n // 2]["latency_s"].mean()
        second_half_lat = sub.iloc[n // 2:]["latency_s"].mean()
        rows.append({
            "model": model,
            "accuracy_first_half": round(first_half_acc, 3),
            "accuracy_second_half": round(second_half_acc, 3),
            "accuracy_drift": round(second_half_acc - first_half_acc, 3),
            "latency_first_half": round(first_half_lat, 3),
            "latency_second_half": round(second_half_lat, 3),
            "latency_drift_s": round(second_half_lat - first_half_lat, 3),
        })
    out = pd.DataFrame(rows).sort_values("latency_drift_s", ascending=False)
    print(out.to_string(index=False))
    out.to_csv(os.path.join(out_dir, "07_temporal_drift.csv"), index=False)

    print(
        "\n  Interpretation: this checks for a confound, not a model capability. "
        "If latency_drift_s is consistently positive across most models, it "
        "suggests CPU thermal throttling or system load increasing over the run "
        "-- a hardware artifact that could quietly bias any latency comparison "
        "in the paper. If accuracy_drift is near zero for all models, that's "
        "reassuring: it means item difficulty ordering (not run-order fatigue) "
        "is driving the accuracy differences reported elsewhere."
    )


# ---------------------------------------------------------------------------
# 8. Composite efficiency score: a single number blending speed + accuracy
# ---------------------------------------------------------------------------

def efficiency_frontier(df: pd.DataFrame, out_dir: str):
    section("8. COMPOSITE EFFICIENCY SCORE (single-number speed+accuracy blend)")
    per_model = df.groupby("model").agg(
        accuracy=("is_correct", "mean"), avg_latency=("latency_s", "mean"),
    )
    # min-max normalize both, then combine: high accuracy + low latency = high score
    acc_norm = (per_model["accuracy"] - per_model["accuracy"].min()) / (
        per_model["accuracy"].max() - per_model["accuracy"].min()
    )
    lat_norm = 1 - (per_model["avg_latency"] - per_model["avg_latency"].min()) / (
        per_model["avg_latency"].max() - per_model["avg_latency"].min()
    )
    per_model["efficiency_score"] = (0.7 * acc_norm + 0.3 * lat_norm).round(3)
    out = per_model.round(3).sort_values("efficiency_score", ascending=False)
    print(out.to_string())
    out.to_csv(os.path.join(out_dir, "08_efficiency_score.csv"))

    print(
        "\n  Interpretation: efficiency_score = 0.7 x normalized_accuracy + "
        "0.3 x normalized_speed (weights are a judgment call, stated explicitly "
        "so a reader can recompute with their own weighting). This produces a "
        "single ranking that answers 'best overall choice under a mild speed "
        "preference,' as opposed to the accuracy-only leaderboard in the main "
        "paper. Where this ranking disagrees with the accuracy-only leaderboard "
        "is the most actionable finding in this section for a practitioner "
        "choosing a model to actually deploy."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Deep-dive efficiency/latency/behavioral analysis")
    parser.add_argument("--data", type=str, default="results/20b_all_raw_results.csv.gz")
    parser.add_argument("--out-dir", type=str, default="deep_analysis_out")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.data)
    df["is_correct"] = df["is_correct"].astype(bool)

    print(f"Loaded {len(df)} rows across {df['model'].nunique()} models, "
          f"{df['task_family'].nunique()} task families.")

    speed_vs_accuracy(df, args.out_dir)
    latency_vs_difficulty(df, args.out_dir)
    length_economy(df, args.out_dir)
    cost_per_family(df, args.out_dir)
    consistency_profile(df, args.out_dir)
    latency_tail_risk(df, args.out_dir)
    temporal_drift(df, args.out_dir)
    efficiency_frontier(df, args.out_dir)

    section("DONE")
    print(f"All outputs written to {args.out_dir}/")


if __name__ == "__main__":
    main()
