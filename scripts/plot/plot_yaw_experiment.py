"""Bar chart comparing IBVS and Diffusion Policy success rates across yaw conditions.

Each method was evaluated from 10 random initializations per condition:
  - yaw = 0 rad
  - yaw ~ U(-pi/4, pi/4) rad  (i.e. -45 to 45 degrees)

Usage:
    python scripts/plot/plot_yaw_experiment.py [--out yaw_experiment.png]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

N_TRIALS = 10
CONDITIONS = ["Yaw = 0 rad", "Yaw in U(−π/4, π/4) rad"]
RESULTS = {
    # method: successes per condition (out of N_TRIALS)
    "IBVS": [10, 10],
    "Diffusion Policy": [9, 6],
}
COLORS = {"IBVS": "#257de0", "Diffusion Policy": "#f47230"}

INK = "#1f1f1f"
MUTED = "#5c5c5c"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="yaw_experiment.png")
    args = parser.parse_args()

    x = np.arange(len(CONDITIONS))
    n_methods = len(RESULTS)
    width = 0.36
    gap = 0.02  # small surface gap between adjacent bars

    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=200)
    for i, (method, successes) in enumerate(RESULTS.items()):
        rates = np.array(successes) / N_TRIALS * 100
        offset = (i - (n_methods - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            rates,
            width - gap,
            label=method,
            color=COLORS[method],
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS, fontsize=14, color=INK)
    ax.set_ylabel("Success rate (%)", fontsize=14, color=INK)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="y", colors=MUTED, length=0, labelsize=13)
    ax.tick_params(axis="x", length=0)

    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)

    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, labelcolor=INK, fontsize=16)

    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
