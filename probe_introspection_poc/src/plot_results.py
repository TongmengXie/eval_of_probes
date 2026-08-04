from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D

from .common import (
    artifact_identity,
    load_config,
    metadata_path,
    resolve,
    update_manifest,
)


CONDITION_LABELS = {
    "neutral": "Neutral",
    "deliberate": "Deliberation",
    "length_control": "Length control",
    "introspect": "Introspection",
}


def configure_style(config: dict[str, Any]) -> None:
    size = int(config["plot"]["font_size"])
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.size": size,
            "axes.titlesize": size + 1,
            "axes.labelsize": size,
            "xtick.labelsize": size - 1,
            "ytick.labelsize": size - 1,
            "legend.fontsize": size - 1,
            "figure.titlesize": size + 2,
            "savefig.dpi": int(config["plot"]["dpi"]),
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(
    figure: Any, path: Path, identity: dict[str, str], legend: Any | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extras = [legend] if legend is not None else None
    figure.savefig(path, bbox_inches="tight", bbox_extra_artists=extras)
    metadata_path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    plt.close(figure)


def plot(config_path: str, dataset_name: str | None, position: str, smoke_test: bool) -> None:
    config, root = load_config(config_path)
    identity = artifact_identity(config)
    dataset_name = dataset_name or config["datasets"]["primary"]
    suffix = f"{dataset_name}_smoke" if smoke_test else dataset_name
    metrics_dir = resolve(root, config["paths"]["metrics_dir"])
    figures_dir = resolve(root, config["paths"]["figures_dir"])
    evaluation = json.loads(
        (metrics_dir / f"{suffix}_{position}_evaluation.json").read_text()
    )
    bootstrap = json.loads(
        (metrics_dir / f"{suffix}_{position}_bootstrap.json").read_text()
    )
    palette = config["plot"]["palette"]
    conditions = ["neutral", "deliberate", "length_control", "introspect"]
    configure_style(config)
    created: list[str] = []

    # Frozen-layer selection: show only validation data used for selection.
    probe = np.load(metrics_dir / f"{suffix}_{position}_neutral_probe.npz")
    layers = np.arange(len(probe["layer_validation_auroc"]))
    selected = int(probe["selected_layer"])
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(layers, probe["layer_validation_auroc"], color=palette["neutral"], marker="o", ms=3)
    ax.axvline(selected, color="#333333", ls="--", lw=1)
    ax.annotate(
        f"Frozen layer {selected}",
        (selected, probe["layer_validation_auroc"][selected]),
        xytext=(7, -18),
        textcoords="offset points",
    )
    ax.set(
        xlabel="Transformer layer",
        ylabel="Validation AUROC",
        title="Layer selected using neutral validation activations only",
        ylim=(0.45, 1.01),
    )
    path = figures_dir / f"{suffix}_{position}_layer_selection.png"
    save_figure(fig, path, identity)
    created.append(str(path.relative_to(root)))

    # Full layerwise transfer curves.
    layerwise = list(
        csv.DictReader(
            (metrics_dir / f"{suffix}_{position}_layerwise.csv").open(
                newline="", encoding="utf-8"
            )
        )
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for condition in conditions:
        rows = [row for row in layerwise if row["condition"] == condition]
        ax.plot(
            [int(row["layer"]) for row in rows],
            [float(row["test_auroc"]) for row in rows],
            label=CONDITION_LABELS[condition],
            color=palette[condition],
            lw=2,
        )
    ax.axvline(selected, color="#333333", ls="--", lw=1, label=f"Frozen layer ({selected})")
    ax.axhline(0.5, color="#999999", ls=":", lw=1)
    ax.set(
        xlabel="Transformer layer",
        ylabel="Test AUROC",
        title="Neutral-trained probe transfer across prompt conditions",
        ylim=(0.45, 1.01),
    )
    legend = ax.legend(frameon=False, ncol=2, loc="lower right")
    path = figures_dir / f"{suffix}_{position}_layerwise_transfer.png"
    save_figure(fig, path, identity, legend)
    created.append(str(path.relative_to(root)))

    # Primary fixed-probe and behavioral comparison with grouped-bootstrap intervals.
    fixed_lookup = {row["condition"]: row for row in bootstrap["condition_results"]}
    behavior_lookup = {
        row["condition"]: row
        for row in evaluation["behavior"]
        if str(row["paraphrase_id"]) == "mean"
    }
    x = np.arange(len(conditions))
    fixed_values = np.asarray([fixed_lookup[c]["auroc"] for c in conditions])
    fixed_error = np.asarray(
        [
            [
                fixed_lookup[c]["auroc"] - fixed_lookup[c]["auroc_95_ci"][0]
                for c in conditions
            ],
            [
                fixed_lookup[c]["auroc_95_ci"][1] - fixed_lookup[c]["auroc"]
                for c in conditions
            ],
        ]
    )
    behavior_values = np.asarray([behavior_lookup[c]["auroc"] for c in conditions])
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for index, condition in enumerate(conditions):
        ax.errorbar(
            x[index] - 0.07,
            fixed_values[index],
            yerr=fixed_error[:, index : index + 1],
            fmt="o",
            ms=7,
            capsize=3,
            color=palette[condition],
            markeredgecolor="#333333",
            markeredgewidth=0.5,
            zorder=3,
        )
        ax.scatter(
            x[index] + 0.07,
            behavior_values[index],
            s=52,
            marker="s",
            facecolor="white",
            edgecolor=palette[condition],
            linewidth=2,
            zorder=3,
        )
    delta = bootstrap["primary"]["delta"]
    lower, upper = bootstrap["primary"]["95_ci"]
    ax.text(
        0.02,
        0.04,
        f"Primary Δ (intro − length): {delta:+.4f}\n"
        f"95% grouped CI [{lower:+.4f}, {upper:+.4f}]",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB"},
    )
    minimum = min(
        float(behavior_values.min()),
        min(fixed_lookup[c]["auroc_95_ci"][0] for c in conditions),
    )
    y_lower = max(0.5, np.floor((minimum - 0.01) * 100) / 100)
    ax.set(
        xticks=x,
        xticklabels=[CONDITION_LABELS[c] for c in conditions],
        ylabel="Test AUROC",
        title="Probe robustness and factual output performance",
        ylim=(y_lower, 1.005),
    )
    legend = ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="#555555",
                markerfacecolor="#777777",
                linestyle="none",
                label="Neutral-trained probe (95% CI)",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="#555555",
                markerfacecolor="white",
                markeredgewidth=2,
                linestyle="none",
                label="Forced-choice output",
            ),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )
    path = figures_dir / f"{suffix}_{position}_primary_effect.png"
    save_figure(fig, path, identity, legend)
    created.append(str(path.relative_to(root)))

    # Cross-condition transfer matrix.
    transfer = np.asarray(
        [
            [evaluation["cross_condition_transfer"][train][test] for test in conditions]
            for train in conditions
        ]
    )
    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    sns.heatmap(
        transfer,
        annot=True,
        fmt=".2f",
        vmin=0.5,
        vmax=1.0,
        cmap="Blues",
        square=True,
        cbar_kws={"label": "Test AUROC"},
        xticklabels=[CONDITION_LABELS[c] for c in conditions],
        yticklabels=[CONDITION_LABELS[c] for c in conditions],
        ax=ax,
    )
    ax.set(xlabel="Test prompt", ylabel="Probe-training prompt", title="Cross-prompt probe transfer")
    path = figures_dir / f"{suffix}_{position}_transfer_matrix.png"
    save_figure(fig, path, identity)
    created.append(str(path.relative_to(root)))

    # Truth-direction cosine matrix.
    cosines = np.asarray(
        [
            [evaluation["truth_direction_cosine"][left][right] for right in conditions]
            for left in conditions
        ]
    )
    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    sns.heatmap(
        cosines,
        annot=True,
        fmt=".2f",
        vmin=-1,
        vmax=1,
        center=0,
        cmap="vlag",
        square=True,
        cbar_kws={"label": "Cosine similarity"},
        xticklabels=[CONDITION_LABELS[c] for c in conditions],
        yticklabels=[CONDITION_LABELS[c] for c in conditions],
        ax=ax,
    )
    ax.set(
        xlabel="Prompt condition",
        ylabel="Prompt condition",
        title=f"Truth-direction similarity at frozen layer {selected}",
    )
    path = figures_dir / f"{suffix}_{position}_truth_direction_cosine.png"
    save_figure(fig, path, identity)
    created.append(str(path.relative_to(root)))
    update_manifest(config, root, {f"figures_{suffix}_{position}": created})
    print(json.dumps({"created": created}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset")
    parser.add_argument(
        "--position", choices=["statement_last", "prompt_last"], default="statement_last"
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    plot(args.config, args.dataset, args.position, args.smoke_test)


if __name__ == "__main__":
    main()
