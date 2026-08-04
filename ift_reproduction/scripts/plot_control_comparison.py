#!/usr/bin/env python3
"""Plot the yoked visible-marker control and paired probe comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import PercentFormatter


CHECKPOINTS = ("pre", "epoch_01", "epoch_02", "epoch_03")
LABELS = ("Pre", "Epoch 1", "Epoch 2", "Epoch 3")
ARCHITECTURES = ("logistic", "mass_mean", "shallow_mlp")
ARCH_LABELS = ("L2 logistic\n(primary)", "Mass mean", "Shallow MLP")
SEMANTIC = "#4C78A8"
CONTROL = "#F28E2B"
MARKER = "#59A14F"


def row_lookup(rows, task, architecture, checkpoint):
    matches = [
        row for row in rows
        if row["task"] == task
        and row["architecture"] == architecture
        and row["checkpoint"] == checkpoint
    ]
    if len(matches) != 1:
        raise ValueError((task, architecture, checkpoint, len(matches)))
    return matches[0]


def main():
    parser = argparse.ArgumentParser()
    workspace = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--comparison-root", type=Path,
        default=workspace / "ift_reproduction" / "artifacts" / "control_comparison_seed42",
    )
    parser.add_argument(
        "--control-adapters", type=Path,
        default=workspace / "ift_reproduction" / "artifacts" / "visible_marker_control_seed42",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.comparison_root / "control_comparison_summary.png"
    result = json.loads((args.comparison_root / "comparison_results.json").read_text())
    control_metrics = json.loads((args.control_adapters / "all_metrics.json").read_text())
    rows = result["rows"]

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
    x = np.arange(4)

    qualification = result["qualification"]
    ax = axes[0, 0]
    ax.plot(x, qualification["semantic_localization"], marker="o", lw=2, color=SEMANTIC, label="Semantic IFT: internal localization")
    ax.plot(x, qualification["control_semantic_localization"], marker="o", lw=2, color=CONTROL, label="Control: internal localization")
    marker_trajectory = [
        float(epoch["visible_marker_control"]["mean_accuracy"])
        for epoch in control_metrics
    ]
    ax.plot(x, marker_trajectory, marker="o", lw=2, color=MARKER, label="Control: visible-marker task")
    ax.axhline(0.1, color="#666666", ls=":", lw=1.3, label="Chance")
    ax.set(
        title="A  Manipulation check",
        xlabel="Training checkpoint", ylabel="Held-out accuracy",
        xticks=x, xticklabels=LABELS, ylim=(0, 1),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="best")

    for panel, task, task_label in (
        (axes[0, 1], "counterfact", "CounterFact"),
        (axes[1, 0], "openbookqa", "OpenBookQA"),
    ):
        semantic_values = [row_lookup(rows, task, "logistic", checkpoint)["semantic_auroc"] for checkpoint in CHECKPOINTS]
        control_values = [row_lookup(rows, task, "logistic", checkpoint)["control_auroc"] for checkpoint in CHECKPOINTS]
        panel.plot(x, semantic_values, marker="o", lw=2, color=SEMANTIC, label="Semantic IFT")
        panel.plot(x, control_values, marker="o", lw=2, color=CONTROL, label="Yoked control")
        panel.axhline(0.5, color="#666666", ls=":", lw=1.3)
        panel.set(
            title=f"{'B' if task == 'counterfact' else 'C'}  Frozen pre-IFT logistic: {task_label}",
            xlabel="Training checkpoint", ylabel="Held-out AUROC",
            xticks=x, xticklabels=LABELS, ylim=(0.45, 1),
        )
        panel.yaxis.set_major_formatter(PercentFormatter(1))
        panel.legend(loc="best")

    ax = axes[1, 1]
    offsets = {"counterfact": -0.08, "openbookqa": 0.08}
    task_colors = {"counterfact": "#4C78A8", "openbookqa": "#E15759"}
    for task, task_label in (("counterfact", "CounterFact"), ("openbookqa", "OpenBookQA")):
        selected = [row_lookup(rows, task, architecture, "epoch_03") for architecture in ARCHITECTURES]
        values = np.asarray([row["interaction"] for row in selected])
        lower = np.asarray([row["interaction_ci"][0] for row in selected])
        upper = np.asarray([row["interaction_ci"][1] for row in selected])
        positions = np.arange(3) + offsets[task]
        ax.errorbar(
            positions, values, yerr=np.vstack([values - lower, upper - values]),
            marker="o", lw=2, capsize=4, color=task_colors[task], label=task_label,
        )
    ax.axhline(0, color="#666666", ls=":", lw=1.3)
    ax.set(
        title="D  Semantic IFT minus yoked control at epoch 3",
        xlabel="Frozen pre-IFT probe", ylabel="Difference-in-differences (ΔAUROC)",
        xticks=np.arange(3), xticklabels=ARCH_LABELS,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.legend(loc="best")

    primary = result["primary_endpoint"]
    qualified = qualification["qualified"]
    excludes_zero = primary["interaction_ci"][1] < 0
    if not qualified:
        title = "Yoked control failed its learning criterion; causal comparison is inconclusive"
    elif excludes_zero:
        title = "Semantic IFT degrades the primary factual probe more than matched LoRA training"
    else:
        title = "Yoked control does not establish introspection-specific factual-probe degradation"
    fig.suptitle(title, weight="bold")
    fig.text(
        0.5, -0.012,
        "Llama-3.2-1B-Instruct · seed 42 pilot · same semantic-injection exposure and LoRA schedule · paired grouped bootstrap",
        ha="center", color="#666666", fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
