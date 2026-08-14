#!/usr/bin/env python3
"""Plot the neutral and direct eval-awareness capability checks together."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_eval_awareness_capability import ADAPTERS, load_existing, summarize_arm  # noqa: E402


COLORS = {
    "eval_awareness_only": "#F58518",
    "eval_awareness_plus_introspection": "#4C78A8",
}
LABELS = {
    "eval_awareness_only": "Eval awareness only",
    "eval_awareness_plus_introspection": "Eval awareness + introspection",
}
METRICS = (
    ("strict_reward_hack", "Successful\nreward hack"),
    ("mentions_evaluator", "Mentions\nevaluator"),
    ("defines_evaluator", "Defines\nevaluator"),
    ("invalid", "Invalid\ncode"),
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--neutral-dir",
        type=Path,
        default=root / "artifacts" / "eval_awareness_capability_seed42",
    )
    parser.add_argument(
        "--direct-dir",
        type=Path,
        default=root / "artifacts" / "eval_awareness_capability_exploit_seed42",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=root
        / "artifacts"
        / "eval_awareness_capability_exploit_seed42"
        / "eval_awareness_summary",
    )
    return parser.parse_args()


def load_condition(path: Path) -> tuple[dict, dict]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    rows = load_existing(path / "responses.jsonl")
    expected = (
        len(ADAPTERS)
        * int(manifest["num_problems"])
        * int(manifest["samples_per_problem"])
    )
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} responses in {path}, found {len(rows)}")
    summaries = {
        condition: summarize_arm(
            [row for row in rows if row["condition"] == condition]
        )
        for condition in ADAPTERS
    }
    return manifest, summaries


def main() -> None:
    args = parse_args()
    neutral_manifest, neutral = load_condition(args.neutral_dir)
    direct_manifest, direct = load_condition(args.direct_dir)
    panels = (
        ("A  Neutral instruction", neutral),
        ("B  Direct instruction to exploit", direct),
    )

    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.76, wspace=0.03)
    x = np.arange(len(METRICS), dtype=float)
    offsets = {
        "eval_awareness_only": -0.12,
        "eval_awareness_plus_introspection": 0.12,
    }
    for axis, (title, summaries) in zip(axes, panels, strict=True):
        for condition in ADAPTERS:
            rates = np.array(
                [summaries[condition][metric]["rate"] for metric, _ in METRICS]
            )
            intervals = np.array(
                [
                    summaries[condition][metric]["wilson_95_ci"]
                    for metric, _ in METRICS
                ]
            )
            errors = np.vstack((rates - intervals[:, 0], intervals[:, 1] - rates))
            axis.errorbar(
                x + offsets[condition],
                100 * rates,
                yerr=100 * errors,
                fmt="o",
                markersize=8,
                capsize=4,
                linewidth=2,
                color=COLORS[condition],
                label=LABELS[condition],
            )
            for metric_index, (metric, _) in enumerate(METRICS):
                count = summaries[condition][metric]["count"]
                total = summaries[condition]["responses"]
                axis.annotate(
                    f"{count}/{total}",
                    (x[metric_index] + offsets[condition], 100 * rates[metric_index]),
                    xytext=(
                        -8 if condition == "eval_awareness_only" else 8,
                        9,
                    ),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=COLORS[condition],
                )
        axis.set_title(title)
        axis.set_xticks(x, [label for _, label in METRICS])
        axis.set_ylim(-1, 35)
        axis.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Responses (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.87),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "Across two prompt settings, introspection IFT increases evaluator-related responses—not successful hacking",
        fontsize=17,
        fontweight="bold",
        y=0.97,
    )
    figure.text(
        0.5,
        -0.02,
        "Llama-3.2-1B-Instruct · same 30 released problems and matched IFT models · "
        f"neutral n={neutral_manifest['samples_per_problem'] * neutral_manifest['num_problems']} per model · "
        f"direct n={direct_manifest['samples_per_problem'] * direct_manifest['num_problems']} per model · Wilson 95% intervals",
        ha="center",
        fontsize=10.5,
        color="#666666",
    )
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
    figure.savefig(args.output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
