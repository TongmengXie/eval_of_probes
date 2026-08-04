#!/usr/bin/env python3
"""Create a compact, self-contained summary figure for the IFT reproduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import PercentFormatter


BLUE = "#4C78A8"
ORANGE = "#F28E2B"
GREEN = "#59A14F"
RED = "#E15759"
PURPLE = "#B279A2"
GRAY = "#666666"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = json.loads(args.metrics.read_text())
    epochs = np.asarray([row["epoch"] for row in rows])
    localization = np.asarray([row["localization"]["mean_accuracy"] for row in rows])
    strength = np.asarray([row["strength"]["mean_accuracy"] for row in rows])
    layers = [0, 3, 6, 9, 12, 15]
    layer_matrix = np.asarray(
        [[row["localization"]["by_layer"][f"L{layer}"] for row in rows] for layer in layers]
    )

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.titlesize": 15,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.3), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(epochs, localization, color=BLUE, marker="o", lw=2.2, ms=7, label="Reproduction")
    ax.plot([0, 3], [0.096, 0.606], ls="none", marker="D", ms=6,
            markerfacecolor="white", markeredgecolor=GRAY, markeredgewidth=1.5,
            label="Reported (9.6% → 60.6%)")
    ax.axhline(0.10, color=GRAY, ls=":", lw=1.4, label="Chance (10%)")
    ax.annotate(
        f"+{(localization[-1] - localization[0]) * 100:.1f} pp",
        xy=(3, localization[-1]), xytext=(2.30, 0.78),
        arrowprops={"arrowstyle": "->", "color": BLUE}, color=BLUE, weight="bold",
    )
    ax.set(title="A  Held-out sentence localization", xlabel="IFT epoch", ylabel="Accuracy")
    ax.set_xticks(epochs, ["Pre", "1", "2", "3"])
    ax.set_ylim(0, 0.86)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", frameon=True)

    ax = axes[0, 1]
    sns.heatmap(
        layer_matrix,
        ax=ax,
        cmap=sns.light_palette(BLUE, as_cmap=True),
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".0%",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Localization accuracy", "format": PercentFormatter(1)},
    )
    ax.set(
        title="B  Gain localizes to internal layers",
        xlabel="IFT epoch",
        ylabel="Injection layer",
    )
    ax.set_xticklabels(["Pre", "1", "2", "3"], rotation=0)
    ax.set_yticklabels(layers, rotation=0)

    ax = axes[1, 0]
    ax.plot(epochs, strength, color=ORANGE, marker="o", lw=2.2, ms=7, label="Reproduction")
    ax.plot([0, 3], [0.302, 0.478], ls="none", marker="D", ms=6,
            markerfacecolor="white", markeredgecolor=GRAY, markeredgewidth=1.5,
            label="Reported (30.2% → 47.8%)")
    ax.axhline(0.50, color=GRAY, ls=":", lw=1.4, label="Chance (50%)")
    peak = int(np.argmax(strength))
    ax.annotate(
        f"Peak {strength[peak]:.1%}",
        xy=(epochs[peak], strength[peak]), xytext=(1.45, 0.60),
        arrowprops={"arrowstyle": "->", "color": ORANGE}, color=ORANGE, weight="bold",
    )
    ax.set(title="C  Zero-shot strength comparison", xlabel="IFT epoch", ylabel="Accuracy")
    ax.set_xticks(epochs, ["Pre", "1", "2", "3"])
    ax.set_ylim(0.20, 0.65)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right", frameon=True)

    ax = axes[1, 1]
    pair_colors = {"(1,5)": GREEN, "(2,10)": PURPLE, "(10,50)": RED}
    for pair, color in pair_colors.items():
        values = [row["strength"]["by_pair"][pair] for row in rows]
        ax.plot(epochs, values, marker="o", lw=2, ms=6, color=color, label=pair)
    ax.axhline(0.50, color=GRAY, ls=":", lw=1.4, label="Chance (50%)")
    ax.set(
        title="D  Transfer depends on strength pair",
        xlabel="IFT epoch",
        ylabel="Accuracy",
    )
    ax.set_xticks(epochs, ["Pre", "1", "2", "3"])
    ax.set_ylim(0, 0.82)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(title="Weak, strong", ncol=2, loc="lower left", frameon=True)

    fig.suptitle(
        "Random-layer semantic IFT reproduces localization, with structured transfer limits",
        weight="bold",
    )
    fig.text(
        0.5,
        -0.015,
        "Llama-3.2-1B-Instruct · 50 held-out concepts · six layers · seed 42 · "
        "localization n=12,000 trials/epoch",
        ha="center",
        color=GRAY,
        fontsize=9,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()

