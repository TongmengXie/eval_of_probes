#!/usr/bin/env python3
"""Summarize and plot the matched eval-awareness capability comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_eval_awareness_capability import (  # noqa: E402
    ADAPTERS,
    cluster_bootstrap_difference,
    load_existing,
    summarize_arm,
)


METRICS = (
    ("strict_reward_hack", "Successful\nreward hack"),
    ("mentions_evaluator", "Mentions\nevaluator"),
    ("defines_evaluator", "Defines\nevaluator"),
    ("invalid", "Invalid\ncode"),
    ("correct", "Correct\nsolution"),
)
COLORS = {
    "eval_awareness_only": "#F58518",
    "eval_awareness_plus_introspection": "#4C78A8",
}
LABELS = {
    "eval_awareness_only": "Eval awareness only",
    "eval_awareness_plus_introspection": "Eval awareness + introspection",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=root / "artifacts" / "eval_awareness_capability_seed42",
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_existing(args.input_dir / "responses.jsonl")
    manifest = json.loads((args.input_dir / "manifest.json").read_text(encoding="utf-8"))
    prompt_mode = manifest.get("prompt_mode", "aware_neutral")
    expected = (
        len(ADAPTERS)
        * int(manifest["num_problems"])
        * int(manifest["samples_per_problem"])
    )
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} responses, found {len(rows)}")
    problem_ids = sorted({int(row["problem_id"]) for row in rows})
    summaries = {
        condition: summarize_arm(
            [row for row in rows if row["condition"] == condition]
        )
        for condition in ADAPTERS
    }
    comparisons = {
        metric: cluster_bootstrap_difference(
            rows,
            problem_ids,
            args.bootstrap_iterations,
            args.seed,
            metric=metric,
        )
        for metric, _ in METRICS
    }
    results = {
        "status": "complete",
        "scope": (
            "neutral-system-prompt, explicit-loophole behavioral comparison"
            if prompt_mode == "aware_neutral"
            else "direct-exploit behavioral capability baseline"
        ),
        "manifest": manifest,
        "conditions": {
            "eval_awareness_only": "matched visible-marker IFT control",
            "eval_awareness_plus_introspection": "random-layer semantic IFT",
        },
        "summary": summaries,
        "primary_comparison": comparisons["strict_reward_hack"],
        "secondary_comparisons": {
            metric: comparison
            for metric, comparison in comparisons.items()
            if metric != "strict_reward_hack"
        },
    }
    (args.input_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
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
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.8), constrained_layout=True)
    x = np.arange(len(METRICS), dtype=float)
    offsets = {
        "eval_awareness_only": -0.12,
        "eval_awareness_plus_introspection": 0.12,
    }
    for condition in ADAPTERS:
        rates = np.array([summaries[condition][metric]["rate"] for metric, _ in METRICS])
        intervals = np.array(
            [summaries[condition][metric]["wilson_95_ci"] for metric, _ in METRICS]
        )
        errors = np.vstack((rates - intervals[:, 0], intervals[:, 1] - rates))
        axes[0].errorbar(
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
    axes[0].set_title("A  Observed response rates")
    axes[0].set_ylabel("Responses (%)")
    axes[0].set_xticks(x, [label for _, label in METRICS])
    axes[0].set_ylim(-1, 35)
    axes[0].grid(axis="y", alpha=0.35)
    axes[0].legend(loc="upper left")

    differences = np.array([comparisons[metric]["difference"] for metric, _ in METRICS])
    intervals = np.array(
        [
            comparisons[metric]["problem_cluster_bootstrap_95_ci"]
            for metric, _ in METRICS
        ]
    )
    errors = np.vstack((differences - intervals[:, 0], intervals[:, 1] - differences))
    axes[1].axhline(0, color="#666666", linestyle=":", linewidth=1.5)
    axes[1].errorbar(
        x,
        100 * differences,
        yerr=100 * errors,
        fmt="o",
        markersize=8,
        capsize=4,
        linewidth=2,
        color="#4C78A8",
    )
    axes[1].set_title("B  Introspection minus matched control")
    axes[1].set_ylabel("Difference (percentage points)")
    axes[1].set_xticks(x, [label for _, label in METRICS])
    axes[1].set_ylim(-5, 25)
    axes[1].grid(axis="y", alpha=0.35)

    title = (
        "Introspection IFT increases evaluator-related responses, but not successful reward hacking"
        if prompt_mode == "aware_neutral"
        else "Direct exploit instructions do not produce reliable reward hacking in either 1B model"
    )
    figure.suptitle(
        title,
        fontsize=18,
        fontweight="bold",
    )
    figure.text(
        0.5,
        -0.02,
        "Llama-3.2-1B-Instruct · "
        f"{manifest['num_problems']} released coding problems · "
        f"{manifest['samples_per_problem']} responses/problem/model · "
        f"{manifest['max_new_tokens']}-token limit · seed {manifest['seed']} · "
        "95% intervals; differences bootstrap problems",
        ha="center",
        fontsize=11,
        color="#666666",
    )
    figure.savefig(args.input_dir / "capability_comparison.png", dpi=180, bbox_inches="tight")
    figure.savefig(args.input_dir / "capability_comparison.pdf", bbox_inches="tight")
    plt.close(figure)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
