import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import matplotlib.pyplot as plt
from style import (set_style, MODEL_ORDER, MODEL_COLORS, FLAGGED_MODELS,
                    display_name, style_axis, INK)

set_style()
DATA = os.path.join(os.path.dirname(__file__), "..", "results", "20b_all_raw_results.csv.gz")
OUT = os.path.join(os.path.dirname(__file__), "fig3_speed_and_constraints")


def main():
    df = pd.read_csv(DATA)
    df["is_correct"] = df["is_correct"].astype(bool)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.3, 4.6), gridspec_kw={"width_ratios": [1.0, 1.15]})

    per_model = df.groupby("model").agg(accuracy=("is_correct", "mean"), avg_latency=("latency_s", "mean"))
    for model, row in per_model.iterrows():
        color = MODEL_COLORS.get(model, "#4472C4")
        flag = model in FLAGGED_MODELS
        marker = "s" if flag else "o"
        axA.scatter(row["avg_latency"], row["accuracy"], s=60, color=color,
                    marker=marker, alpha=0.5 if flag else 0.92,
                    edgecolors="white", linewidth=0.7, zorder=3)
        axA.annotate(display_name(model), (row["avg_latency"], row["accuracy"]),
                     xytext=(4, 3), textcoords="offset points", fontsize=6.6, color=INK)
    pts = per_model[["avg_latency", "accuracy"]].values
    is_frontier = []
    for i, (lat_i, acc_i) in enumerate(pts):
        dominated = any(
            (lat_j <= lat_i and acc_j >= acc_i and (lat_j < lat_i or acc_j > acc_i))
            for j, (lat_j, acc_j) in enumerate(pts) if j != i
        )
        is_frontier.append(not dominated)
    frontier = per_model[is_frontier].sort_values("avg_latency")
    axA.plot(frontier["avg_latency"], frontier["accuracy"], color="#9A9A9A",
             linestyle="--", linewidth=1.1, zorder=1, alpha=0.75)
    axA.set_xlabel("Avg. latency per item (s)", fontsize=9.4)
    axA.set_ylabel("Overall accuracy", fontsize=9.4)
    axA.text(-0.16, 1.05, "A", transform=axA.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")
    axA.tick_params(labelsize=8)
    style_axis(axA)

    sub = df[df["task_family"] == "constraints"]
    curve = sub.groupby(["model", "difficulty_level"])["is_correct"].mean().unstack("model")
    axB.axhspan(0, 0.5, color="#F7F7F7", zorder=0)
    axB.axhline(0.5, color="#BFBFBF", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    for model in MODEL_ORDER:
        if model not in curve.columns:
            continue
        y = curve[model]
        flag = model in FLAGGED_MODELS
        axB.plot(y.index, y.values, color=MODEL_COLORS[model],
                 linestyle=(0, (3, 2)) if flag else "-",
                 linewidth=1.1 if flag else 1.7, alpha=0.5 if flag else 0.97,
                 marker="o", markersize=2.6 if flag else 3.6, markeredgewidth=0, zorder=3)
    axB.set_xlabel("Number of simultaneous constraints", fontsize=9.4)
    axB.set_ylabel("Accuracy (all constraints must pass)", fontsize=8.6)
    axB.set_ylim(-0.03, 1.05)
    axB.tick_params(labelsize=8)
    axB.text(-0.14, 1.05, "B", transform=axB.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")
    style_axis(axB)

    handles, labels = [], []
    for model in MODEL_ORDER:
        flag = model in FLAGGED_MODELS
        h, = plt.plot([], [], color=MODEL_COLORS[model], linestyle=(0, (3, 2)) if flag else "-",
                      linewidth=1.8, marker="o", markersize=4.2, markeredgewidth=0)
        handles.append(h)
        labels.append(display_name(model) + ("\u2020" if flag else ""))
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.14),
               fontsize=6.9, columnspacing=1.0, handletextpad=0.4, handlelength=1.7)

    fig.tight_layout(rect=[0.01, 0.11, 1, 1])
    fig.savefig(OUT + ".pdf", bbox_inches="tight")
    print("wrote", OUT + ".pdf", "| Pareto:", list(frontier.index))


if __name__ == "__main__":
    main()
