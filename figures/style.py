"""
Shared plotting style for every figure in the paper. One palette, one
typography system, used identically across all five figures so a model
or task family always maps to the same color everywhere.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl

MODEL_ORDER = [
    "llama3.2:3b", "gemma3:4b", "qwen2.5:3b", "gemma2:2b", "phi3:mini",
    "gemma3:1b", "qwen2.5:1.5b", "qwen2.5:0.5b", "smollm2:1.7b",
    "llama3.2:1b", "granite3.1-moe:1b", "tinyllama", "stablelm2:1.6b",
    "deepseek-r1:1.5b",
]

MODEL_DISPLAY_NAMES = {
    "llama3.2:3b": "Llama 3.2 3B", "gemma3:4b": "Gemma 3 4B",
    "qwen2.5:3b": "Qwen 2.5 3B", "gemma2:2b": "Gemma 2 2B",
    "phi3:mini": "Phi-3 Mini", "gemma3:1b": "Gemma 3 1B",
    "qwen2.5:1.5b": "Qwen 2.5 1.5B", "qwen2.5:0.5b": "Qwen 2.5 0.5B",
    "smollm2:1.7b": "SmolLM2 1.7B", "llama3.2:1b": "Llama 3.2 1B",
    "granite3.1-moe:1b": "Granite 3.1 MoE 1B", "tinyllama": "TinyLlama 1.1B",
    "stablelm2:1.6b": "StableLM 2 1.6B", "deepseek-r1:1.5b": "DeepSeek-R1 1.5B",
}

FAMILY_ORDER = ["composition", "constraints", "entity_tracking", "counting"]
FAMILY_DISPLAY_NAMES = {
    "composition": "Composition", "constraints": "Constraints",
    "entity_tracking": "Entity Tracking", "counting": "Counting",
}

# One qualitative palette, cool -> warm, reused identically in every figure.
_PALETTE = [
    "#1F4E79", "#2E7D8C", "#3E9188", "#5FA372", "#8CAA4E", "#C9A227",
    "#D98F32", "#D9722E", "#C85A4E", "#B14A6B", "#8C4A8C", "#5C4A8C",
    "#9A9A9A", "#6E6E6E",
]
MODEL_COLORS = dict(zip(MODEL_ORDER, _PALETTE))

FAMILY_COLORS = {
    "composition": "#1F4E79", "constraints": "#C9A227",
    "entity_tracking": "#3E9188", "counting": "#C85A4E",
}

FLAGGED_MODELS = {"deepseek-r1:1.5b", "stablelm2:1.6b"}

INK = "#181818"
GRID = "#E8E8E8"
SPINE = "#AFAFAF"
BG = "#FFFFFF"
SUBTLE_TEXT = "#5A5A5A"


def set_style():
    mpl.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11, "axes.labelsize": 12, "axes.labelcolor": INK,
        "axes.edgecolor": SPINE, "axes.linewidth": 0.9,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "grid.color": GRID, "grid.linewidth": 0.7,
        "legend.frameon": False, "legend.fontsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300, "figure.dpi": 150, "axes.axisbelow": True,
    })


def display_name(m): return MODEL_DISPLAY_NAMES.get(m, m)
def family_name(f): return FAMILY_DISPLAY_NAMES.get(f, f)
def get_color(m): return MODEL_COLORS.get(m, "#4472C4")


def style_axis(ax):
    ax.grid(True, axis="y", zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(SPINE)
