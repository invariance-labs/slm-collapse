import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import (set_style, FAMILY_ORDER, FAMILY_COLORS, family_name, style_axis, INK)

set_style()
DATA = os.path.join(os.path.dirname(__file__), "..", "results", "20b_all_raw_results.csv.gz")
OUT = os.path.join(os.path.dirname(__file__), "fig6_family_variability")


def main():
    df = pd.read_csv(DATA)
    df["is_correct"] = df["is_correct"].astype(bool)

    per_level = (
        df.groupby(["model", "task_family", "difficulty_level"])["is_correct"]
        .mean().reset_index()
    )

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    positions = []
    data_by_family = []
    for i, fam in enumerate(FAMILY_ORDER):
        vals = per_level.loc[per_level["task_family"] == fam, "is_correct"].values
        data_by_family.append(vals)
        positions.append(i)

    bp = ax.boxplot(
        data_by_family, positions=positions, widths=0.55, patch_artist=True,
        showfliers=True, medianprops=dict(color=INK, linewidth=1.5),
        whiskerprops=dict(color="#6E6E6E", linewidth=1.0),
        capprops=dict(color="#6E6E6E", linewidth=1.0),
        flierprops=dict(marker="o", markersize=3.2, markerfacecolor="#9A9A9A",
                         markeredgewidth=0, alpha=0.5),
        boxprops=dict(linewidth=1.0),
    )
    for patch, fam in zip(bp["boxes"], FAMILY_ORDER):
        patch.set_facecolor(FAMILY_COLORS[fam])
        patch.set_alpha(0.55)
        patch.set_edgecolor(FAMILY_COLORS[fam])

    rng = np.random.default_rng(0)
    for i, fam in enumerate(FAMILY_ORDER):
        vals = data_by_family[i]
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=10,
                   color=FAMILY_COLORS[fam], alpha=0.35, zorder=3, edgecolors="none")

    ax.set_xticks(positions)
    ax.set_xticklabels([family_name(f) for f in FAMILY_ORDER], fontsize=9.5)
    ax.set_ylabel("Accuracy at a given\n(model, difficulty level) pair", fontsize=8.6)
    ax.set_ylim(-0.03, 1.05)
    ax.tick_params(labelsize=8)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(OUT + ".pdf", bbox_inches="tight")
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
