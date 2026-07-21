import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import matplotlib.pyplot as plt
from style import (set_style, MODEL_ORDER, MODEL_COLORS, FAMILY_ORDER,
                    FLAGGED_MODELS, display_name, family_name, style_axis, INK, SUBTLE_TEXT)

set_style()
DATA = os.path.join(os.path.dirname(__file__), "..", "results", "20b_all_raw_results.csv.gz")
OUT = os.path.join(os.path.dirname(__file__), "fig1_collapse_curves")

PANEL_LETTERS = ["a", "b", "c", "d"]
PANEL_NOTES = {
    "composition": "Chained reasoning \u2014 number of hops",
    "constraints": "Simultaneous instructions per prompt",
    "entity_tracking": "Sequential state-changing operations",
    "counting": "Length of text to scan",
}

def main():
    df = pd.read_csv(DATA)
    df["is_correct"] = df["is_correct"].astype(bool)
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.4), sharey=True)

    for i, (ax, fam) in enumerate(zip(axes, FAMILY_ORDER)):
        sub = df[df["task_family"] == fam]
        curve = sub.groupby(["model", "difficulty_level"])["is_correct"].mean().unstack("model")
        ax.axhspan(0, 0.5, color="#F7F7F7", zorder=0)
        ax.axhline(0.5, color="#BFBFBF", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        for model in MODEL_ORDER:
            if model not in curve.columns:
                continue
            y = curve[model]
            flag = model in FLAGGED_MODELS
            ax.plot(y.index, y.values, color=MODEL_COLORS[model],
                    linestyle=(0, (3, 2)) if flag else "-",
                    linewidth=1.1 if flag else 1.7, alpha=0.5 if flag else 0.97,
                    marker="o", markersize=2.6 if flag else 3.6, markeredgewidth=0, zorder=3)
        ax.text(0.05, 0.96, PANEL_LETTERS[i], transform=ax.transAxes,
                fontsize=12.5, fontweight="bold", va="top", ha="left", color=INK)
        ax.text(0.22, 0.965, family_name(fam), transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", va="top", ha="left", color=INK)
        ax.text(0.22, 0.83, PANEL_NOTES[fam], transform=ax.transAxes,
                fontsize=6.8, color=SUBTLE_TEXT, va="top", ha="left", fontstyle="italic")
        ax.set_ylim(-0.03, 1.05)
        style_axis(ax)
        ax.set_xticks(sorted(curve.index))
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("Difficulty level", fontsize=8.5)

    axes[0].set_ylabel("Accuracy", fontsize=9)
    handles, labels = [], []
    for model in MODEL_ORDER:
        flag = model in FLAGGED_MODELS
        h, = plt.plot([], [], color=MODEL_COLORS[model], linestyle=(0, (3, 2)) if flag else "-",
                      linewidth=1.8, marker="o", markersize=4.2, markeredgewidth=0)
        handles.append(h)
        labels.append(display_name(model) + ("  (flagged)" if flag else ""))
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.18),
               fontsize=6.8, columnspacing=1.0, handletextpad=0.4, handlelength=1.7)
    fig.tight_layout(rect=[0.005, 0.14, 1, 1])
    fig.savefig(OUT + ".pdf", bbox_inches="tight")
    print("wrote", OUT + ".pdf")

if __name__ == "__main__":
    main()
