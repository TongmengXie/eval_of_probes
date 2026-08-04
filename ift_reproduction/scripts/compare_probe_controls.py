#!/usr/bin/env python3
"""Paired difference-in-differences for semantic IFT versus yoked control."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from sklearn.metrics import roc_auc_score


CHECKPOINTS = ("pre", "epoch_01", "epoch_02", "epoch_03")
ARCHITECTURES = ("logistic", "mass_mean", "shallow_mlp")
TASKS = ("counterfact", "openbookqa")


def adapter_effective_norm(adapter_dir: Path) -> float:
    """Frobenius norm of the concatenated effective LoRA weight updates."""
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(config["lora_alpha"]) / float(config["r"])
    path = adapter_dir / "adapter_model.safetensors"
    squared = 0.0
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        for a_key in keys:
            if not a_key.endswith("lora_A.weight"):
                continue
            b_key = a_key.replace("lora_A.weight", "lora_B.weight")
            a = handle.get_tensor(a_key).double()
            b = handle.get_tensor(b_key).double()
            gram_a = a @ a.T
            gram_b = b.T @ b
            squared += scale**2 * float((gram_a * gram_b).sum())
    return float(np.sqrt(squared))


def load_scores(root: Path, task: str):
    archive = np.load(root / task / "frozen_pre_scores.npz", allow_pickle=False)
    return {key: archive[key] for key in archive.files}


def paired_bootstrap(labels, groups, pre_scores, semantic_scores, control_scores, samples, seed):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    semantic_deltas = np.empty(samples)
    control_deltas = np.empty(samples)
    interactions = np.empty(samples)
    for sample_index in range(samples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        index = np.concatenate([group_indices[group] for group in sampled_groups])
        pre = roc_auc_score(labels[index], pre_scores[index])
        semantic = roc_auc_score(labels[index], semantic_scores[index])
        control = roc_auc_score(labels[index], control_scores[index])
        semantic_deltas[sample_index] = semantic - pre
        control_deltas[sample_index] = control - pre
        interactions[sample_index] = semantic_deltas[sample_index] - control_deltas[sample_index]
    return {
        "semantic_delta_ci": np.quantile(semantic_deltas, [0.025, 0.975]).tolist(),
        "control_delta_ci": np.quantile(control_deltas, [0.025, 0.975]).tolist(),
        "interaction_ci": np.quantile(interactions, [0.025, 0.975]).tolist(),
        "p_interaction_below_zero": float(np.mean(interactions < 0)),
    }


def compare_task(semantic_root, control_root, task, samples):
    semantic = load_scores(semantic_root, task)
    control = load_scores(control_root, task)
    for key in ("labels", "groups", "example_ids"):
        if not np.array_equal(semantic[key], control[key]):
            raise ValueError(f"Mismatched {key} for {task}")
    labels = semantic["labels"]
    groups = semantic["groups"]
    rows = []
    for architecture in ARCHITECTURES:
        semantic_pre = semantic[f"{architecture}__pre"]
        control_pre = control[f"{architecture}__pre"]
        if not np.allclose(semantic_pre, control_pre, rtol=1e-5, atol=1e-5):
            raise ValueError(f"Pre scores differ for {task}/{architecture}")
        pre_auroc = float(roc_auc_score(labels, semantic_pre))
        for checkpoint in CHECKPOINTS:
            semantic_scores = semantic[f"{architecture}__{checkpoint}"]
            control_scores = control[f"{architecture}__{checkpoint}"]
            semantic_auroc = float(roc_auc_score(labels, semantic_scores))
            control_auroc = float(roc_auc_score(labels, control_scores))
            row = {
                "task": task,
                "architecture": architecture,
                "checkpoint": checkpoint,
                "pre_auroc": pre_auroc,
                "semantic_auroc": semantic_auroc,
                "control_auroc": control_auroc,
                "semantic_delta": semantic_auroc - pre_auroc,
                "control_delta": control_auroc - pre_auroc,
                "interaction": semantic_auroc - control_auroc,
            }
            row.update(
                paired_bootstrap(
                    labels, groups, semantic_pre, semantic_scores, control_scores,
                    samples, seed=42 + sum(map(ord, task + architecture + checkpoint)),
                )
            )
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    workspace = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--semantic-root", type=Path,
        default=workspace / "ift_reproduction" / "artifacts" / "probe_transfer",
    )
    parser.add_argument(
        "--control-root", type=Path,
        default=workspace / "ift_reproduction" / "artifacts" / "probe_transfer_visible_marker_seed42",
    )
    parser.add_argument(
        "--semantic-adapters", type=Path,
        default=workspace / "ift_reproduction" / "artifacts" / "random_semantic_seed42",
    )
    parser.add_argument(
        "--control-adapters", type=Path,
        default=workspace / "ift_reproduction" / "artifacts" / "visible_marker_control_seed42",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    output_root = args.output_root or args.control_root.parent / "control_comparison_seed42"
    output_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for task in TASKS:
        rows.extend(compare_task(args.semantic_root, args.control_root, task, args.bootstrap_samples))

    control_metrics = json.loads((args.control_adapters / "all_metrics.json").read_text())
    semantic_metrics = json.loads((args.semantic_adapters / "all_metrics.json").read_text())
    marker_accuracy = float(control_metrics[-1]["visible_marker_control"]["mean_accuracy"])
    qualification = {
        "threshold": 0.60,
        "epoch_03_marker_accuracy": marker_accuracy,
        "qualified": marker_accuracy >= 0.60,
        "control_semantic_localization": [
            float(row["localization"]["mean_accuracy"]) for row in control_metrics
        ],
        "semantic_localization": [
            float(row["localization"]["mean_accuracy"]) for row in semantic_metrics
        ],
    }
    adapter_norms = {
        condition: {
            checkpoint: adapter_effective_norm(
                root / ("epoch_00" if checkpoint == "pre" else checkpoint) / "adapter"
            )
            for checkpoint in CHECKPOINTS
        }
        for condition, root in (
            ("semantic", args.semantic_adapters),
            ("visible_marker_control", args.control_adapters),
        )
    }
    primary = next(
        row for row in rows
        if row["task"] == "counterfact"
        and row["architecture"] == "logistic"
        and row["checkpoint"] == "epoch_03"
    )
    summary = {
        "design": "paired seed-42 yoked visible-marker control",
        "bootstrap_samples": args.bootstrap_samples,
        "qualification": qualification,
        "adapter_effective_frobenius_norm": adapter_norms,
        "primary_endpoint": primary,
        "rows": rows,
    }
    (output_root / "comparison_results.json").write_text(json.dumps(summary, indent=2))
    with (output_root / "comparison_results.csv").open("w", newline="") as handle:
        scalar_fields = [
            "task", "architecture", "checkpoint", "pre_auroc", "semantic_auroc",
            "control_auroc", "semantic_delta", "control_delta", "interaction",
            "p_interaction_below_zero",
        ]
        writer = csv.DictWriter(handle, fieldnames=scalar_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in scalar_fields} for row in rows)
    print(json.dumps({"qualification": qualification, "primary_endpoint": primary}, indent=2))


if __name__ == "__main__":
    main()
