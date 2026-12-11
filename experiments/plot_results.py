"""Figures for the exact-mode experiments (reads results/*.json, writes results/*.png)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
# Fixed entity -> colour (categorical slots in order); references stay in neutral ink.
COLORS = {"cg": "#2a78d6", "fidreg_adam": "#eb6834", "fidreg_sgd": "#1baf7a", "pwo_adam": "#eda100"}
LABELS = {
    "cg": "matrix-free CG (linearized)",
    "fidreg_adam": "fidelity regression + Adam",
    "fidreg_sgd": "fidelity regression + GD",
    "pwo_adam": "PWO surrogate + Adam",
    "gradient": "energy gradient",
    "sr_lam1e-06": "MinSR, shift 1e-6",
}
MARKERS = {"cg": "o", "fidreg_adam": "s", "fidreg_sgd": "^", "pwo_adam": "D"}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def plot_inner(tag: str):
    rep = json.loads((RESULTS / f"inner_vs_sr_{tag}.json").read_text())
    ks = rep["K"]
    names = list(rep["ckpts"])
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names) + 0.6, 3.6), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        ck = rep["ckpts"][name]
        for ref, style in (("sr_lam1e-06", "--"), ("gradient", ":")):
            ax.axhline(ck["methods"][ref]["eta"][0], color=MUTED, linestyle=style, linewidth=1.2)
            ax.text(ks[-1], ck["methods"][ref]["eta"][0] + 0.015, LABELS[ref], color=MUTED, fontsize=8, ha="right")
        for key, color in COLORS.items():
            ax.plot(ks, ck["methods"][key]["eta"], color=color, marker=MARKERS[key], markersize=6, linewidth=2, label=LABELS[key])
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("inner iterations K")
        ax.set_title(f"energy error {ck['rel_err']:.0e}", fontsize=10, loc="left")
    axes[0][0].set_ylabel("fraction of SR-optimal progress (eta)")
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"How much of the SR direction a K-step inner loop recovers ({tag})", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / f"inner_vs_sr_{tag}.png", dpi=160)
    plt.close(fig)


def plot_training(tags: list[str], out: str, labels: dict[str, str] | None = None):
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, tag in enumerate(tags):
        run = json.loads((RESULTS / f"train_{tag}.json").read_text())
        err = np.clip(np.array(run["log"]["rel_err"]), 1e-12, None)
        is_ref = run["args"]["method"] == "sr"
        ax.plot(
            np.arange(len(err)),
            err,
            color=INK if is_ref else palette[(i - 1) % len(palette)],
            linestyle="--" if is_ref else "-",
            linewidth=2,
            label=(labels or {}).get(tag, tag),
        )
    ax.set_yscale("log")
    ax.set_xlabel("outer steps (= local-energy evaluations)")
    ax.set_ylabel("relative energy error")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{out}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "inner":
        for t in sys.argv[2:]:
            plot_inner(t)
    elif kind == "train":
        plot_training(sys.argv[3:], sys.argv[2])
