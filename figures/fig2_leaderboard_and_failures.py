import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import (set_style, MODEL_COLORS, FLAGGED_MODELS, display_name, style_axis, INK)

set_style()
DATA = os.path.join(os.path.dirname(__file__), "..", "results", "20b_all_raw_results.csv.gz")
OUT = os.path.join(os.path.dirname(__file__), "fig2_leaderboard_and_failures")

MODE_COLORS = {
    "Correct": "#1F4E79",
    "Clean, wrong answer": "#8CAA4E",
    "Verbose, wrong answer": "#C9A227",
    "Preamble, no answer reached": "#C85A4E",
    "Empty output": "#9A9A9A",
}
MODE_ORDER = list(MODE_COLORS.keys())


def classify(row):
    if bool(row.get("had_error", False)):
        return "Empty output"
    if row["is_correct"]:
        return "Correct"
    out = str(row["raw_output"]) if pd.notna(row["raw_output"]) else ""
    out = out.strip()
    if out == "":
        return "Empty output"
    lower = out.lower()
    starts_filler = lower.startswith(("sure", "yes,", "answer:", "okay", "here's", "certainly", "let me", "<think>"))
    is_short = len(out.split()) <= 3
    if starts_filler and not is_short:
        return "Preamble, no answer reached"
    if is_short:
        return "Clean, wrong answer"
    return "Verbose, wrong answer"


def bootstrap_ci(values, n_boot=3000, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    boots = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return vals.mean(), lo, hi


def main():
    df = pd.read_csv(DATA)
    df["is_correct"] = df["is_correct"].astype(bool)
    if "had_error" not in df.columns:
        df["had_error"] = df["error"].notna() if "error" in df.columns else False
    df["failure_mode"] = df.apply(classify, axis=1)

    overall = df.groupby("model")["is_correct"].mean().sort_values()
    models = list(overall.index)
    y = np.arange(len(models))

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.3, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    means, los, his = [], [], []
    for m in models:
        vals = df.loc[df["model"] == m, "is_correct"].values
        mean, lo, hi = bootstrap_ci(vals)
        means.append(mean); los.append(mean - lo); his.append(hi - mean)
    for i, (m, mean, lo_e, hi_e) in enumerate(zip(models, means, los, his)):
        color = MODEL_COLORS[m]
        flag = m in FLAGGED_MODELS
        axA.barh(i, mean, color=color, alpha=0.55 if flag else 0.95, height=0.64,
                 zorder=3, edgecolor="white", linewidth=0.4)
        axA.errorbar(mean, i, xerr=[[lo_e], [hi_e]], color=INK, elinewidth=0.9,
                     capsize=2.0, capthick=0.9, zorder=4, fmt="none")
    axA.set_yticks(y)
    axA.set_yticklabels([display_name(m) + ("\u2020" if m in FLAGGED_MODELS else "") for m in models], fontsize=8.4)
    axA.set_xlabel("Overall accuracy (95% CI)", fontsize=9.4)
    axA.set_xlim(0, 0.55)
    axA.text(-0.32, 1.03, "A", transform=axA.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")
    style_axis(axA)
    axA.grid(True, axis="x", zorder=0)
    axA.grid(False, axis="y")

    tbl = df.groupby(["model", "failure_mode"]).size().unstack("failure_mode", fill_value=0)
    tbl = tbl.reindex(index=models, columns=MODE_ORDER, fill_value=0)
    pct = tbl.div(tbl.sum(axis=1), axis=0) * 100
    left = np.zeros(len(models))
    for mode in MODE_ORDER:
        vals = pct[mode].values
        axB.barh(y, vals, left=left, color=MODE_COLORS[mode], label=mode,
                 height=0.64, edgecolor="white", linewidth=0.4, zorder=3)
        left += vals
    axB.set_yticks(y)
    axB.set_yticklabels([])
    axB.set_xlabel("Share of responses (%)", fontsize=9.4)
    axB.set_xlim(0, 100)
    axB.text(-0.03, 1.03, "B", transform=axB.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")
    style_axis(axB)
    axB.grid(True, axis="x", zorder=0)
    axB.grid(False, axis="y")
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.6,
               columnspacing=0.9, handletextpad=0.4)

    for ax in (axA, axB):
        ax.set_ylim(-0.6, len(models) - 0.4)

    fig.tight_layout(rect=[0.01, 0.10, 1, 1])
    fig.savefig(OUT + ".pdf", bbox_inches="tight")
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
