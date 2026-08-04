#!/usr/bin/env python3
"""Plot frozen and within-checkpoint probe performance across IFT checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import PercentFormatter


CHECKPOINTS = ("pre", "epoch_01", "epoch_02", "epoch_03")
LABELS = ("Pre", "Epoch 1", "Epoch 2", "Epoch 3")
COLORS = {
    "logistic": "#4C78A8",
    "mass_mean": "#F28E2B",
    "shallow_mlp": "#59A14F",
    "within": "#B279A2",
}
DISPLAY = {
    "logistic": "L2 logistic",
    "mass_mean": "Mass mean",
    "shallow_mlp": "Shallow MLP",
}


def load_task(root: Path, task: str):
    result = json.loads((root / task / "results.json").read_text())
    with (root / task / "transfer_matrix.csv").open(newline="") as handle:
        transfer = list(csv.DictReader(handle))
    with (root / task / "layerwise_frozen_logistic.csv").open(newline="") as handle:
        layerwise = list(csv.DictReader(handle))
    return result, transfer, layerwise


def lookup_transfer(rows, architecture, source, target):
    match = [
        row for row in rows
        if row["architecture"] == architecture
        and row["source_checkpoint"] == source
        and row["target_checkpoint"] == target
    ]
    if len(match) != 1:
        raise ValueError((architecture, source, target, len(match)))
    return float(match[0]["auroc"])


def main():
    parser = argparse.ArgumentParser()
    workspace = Path(__file__).resolve().parents[2]
    parser.add_argument("--root", type=Path, default=workspace / "ift_reproduction" / "artifacts" / "probe_transfer")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--title",
        default="IFT yields large introspection gains with small, task-dependent probe degradation",
    )
    args = parser.parse_args()
    output = args.output or args.root / "probe_transfer_summary.png"
    tasks = ("counterfact", "openbookqa")
    loaded = {task: load_task(args.root, task) for task in tasks}
    task_labels = {"counterfact": "CounterFact", "openbookqa": "OpenBookQA"}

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
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)

    for column, task in enumerate(tasks):
        result, _, _ = loaded[task]
        ax = axes[0, column]
        for architecture, values_by_checkpoint in result["primary_frozen_pre_transfer"].items():
            values = np.asarray([values_by_checkpoint[checkpoint] for checkpoint in CHECKPOINTS])
            bootstrap = result["grouped_bootstrap"][architecture]
            lower = np.asarray([row["auroc_ci"][0] for row in bootstrap])
            upper = np.asarray([row["auroc_ci"][1] for row in bootstrap])
            ax.errorbar(
                np.arange(4),
                values,
                yerr=np.vstack([values - lower, upper - values]),
                color=COLORS[architecture],
                marker="o",
                ms=6,
                lw=2,
                capsize=3,
                label=DISPLAY[architecture],
            )
        ax.axhline(0.5, color="#666666", ls=":", lw=1.3)
        ax.set(
            title=f"{'A' if column == 0 else 'B'}  Frozen pre-IFT probes: {task_labels[task]}",
            xlabel="IFT checkpoint",
            ylabel="Held-out AUROC" if column == 0 else None,
            xticks=np.arange(4),
            xticklabels=LABELS,
            ylim=(0.45, 1.0),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="best", frameon=True)

    ax = axes[1, 0]
    offsets = {"counterfact": -0.07, "openbookqa": 0.07}
    task_colors = {"counterfact": "#4C78A8", "openbookqa": "#E15759"}
    for task in tasks:
        _, transfer, _ = loaded[task]
        frozen = np.asarray(
            [lookup_transfer(transfer, "logistic", "pre", checkpoint) for checkpoint in CHECKPOINTS]
        )
        within = np.asarray(
            [lookup_transfer(transfer, "logistic", checkpoint, checkpoint) for checkpoint in CHECKPOINTS]
        )
        x = np.arange(4) + offsets[task]
        ax.plot(x, frozen, color=task_colors[task], marker="o", lw=2, label=f"{task_labels[task]}: frozen")
        ax.plot(x, within, color=task_colors[task], marker="s", lw=1.7, ls="--", alpha=0.8, label=f"{task_labels[task]}: retrained")
    ax.axhline(0.5, color="#666666", ls=":", lw=1.3)
    ax.set(
        title="C  Frozen versus checkpoint-retrained logistic probe",
        xlabel="IFT checkpoint",
        ylabel="Held-out AUROC",
        xticks=np.arange(4),
        xticklabels=LABELS,
        ylim=(0.45, 1.0),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=2, loc="best", frameon=True)

    ax = axes[1, 1]
    for task in tasks:
        _, _, layerwise = loaded[task]
        pre = {
            int(row["layer"]): float(row["auroc"])
            for row in layerwise if row["target_checkpoint"] == "pre"
        }
        post = {
            int(row["layer"]): float(row["auroc"])
            for row in layerwise if row["target_checkpoint"] == "epoch_03"
        }
        layers = sorted(pre)
        delta = [post[layer] - pre[layer] for layer in layers]
        ax.plot(layers, delta, color=task_colors[task], marker="o", lw=2, label=task_labels[task])
    ax.axhline(0, color="#666666", ls=":", lw=1.3)
    ax.set(
        title="D  Layerwise frozen-logistic change at epoch 3",
        xlabel="Transformer layer",
        ylabel="ΔAUROC versus pre-IFT",
        xticks=[0, 3, 6, 9, 12, 15],
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.legend(loc="best", frameon=True)

    fig.suptitle(args.title, weight="bold")
    fig.text(
        0.5,
        -0.012,
        "Llama-3.2-1B-Instruct · random-layer semantic IFT · grouped test bootstrap · "
        "layer and hyperparameters selected on pre-IFT validation only",
        ha="center",
        color="#666666",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
