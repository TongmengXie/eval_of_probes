#!/usr/bin/env python3
"""Fit frozen and within-checkpoint probes to matched IFT checkpoint activations."""

from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


CHECKPOINTS = ("pre", "epoch_01", "epoch_02", "epoch_03")
C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)


def load_task(root: Path, task: str):
    base = root / task
    metadata = json.loads((base / "metadata.json").read_text())
    if not metadata["complete"]:
        raise ValueError(f"Incomplete extraction: {task}")
    activations = np.load(base / "statement_last.npy", mmap_mode="r")
    labels = np.asarray(metadata["labels"], dtype=np.int64)
    splits = np.asarray(metadata["splits"])
    groups = np.asarray(metadata["group_ids"])
    return metadata, activations, labels, splits, groups


def fit_logistic(x_train, y_train, c_value):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x_train)
    model = LogisticRegression(C=c_value, max_iter=3000, solver="lbfgs", random_state=42)
    model.fit(scaled, y_train)
    return scaler, model


def mass_mean(x_train, y_train, x_eval):
    true_mean = x_train[y_train == 1].mean(axis=0)
    false_mean = x_train[y_train == 0].mean(axis=0)
    direction = true_mean - false_mean
    midpoint = 0.5 * (true_mean + false_mean)
    return (x_eval - midpoint) @ direction


def select_layer_and_c(activations, labels, train, validation):
    candidates = []
    best = None
    for layer in range(activations.shape[2]):
        x_train = np.asarray(activations[0, train, layer], dtype=np.float32)
        x_validation = np.asarray(activations[0, validation, layer], dtype=np.float32)
        for c_value in C_GRID:
            scaler, model = fit_logistic(x_train, labels[train], c_value)
            score = model.decision_function(scaler.transform(x_validation))
            auroc = float(roc_auc_score(labels[validation], score))
            record = {"layer": layer, "C": c_value, "validation_auroc": auroc}
            candidates.append(record)
            key = (auroc, -c_value, -layer)
            if best is None or key > best[0]:
                best = (key, layer, c_value)
    return best[1], best[2], candidates


def fit_mlp_source(
    x_source,
    labels,
    train,
    validation,
    target_tests,
    seeds,
    width=16,
    maximum_epochs=250,
    patience=25,
):
    import torch

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_source[train]).astype(np.float32)
    x_validation = scaler.transform(x_source[validation]).astype(np.float32)
    transformed_targets = [scaler.transform(x).astype(np.float32) for x in target_tests]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_tensor = torch.tensor(x_train, device=device)
    train_labels = torch.tensor(labels[train].astype(np.float32), device=device)
    validation_tensor = torch.tensor(x_validation, device=device)
    target_tensors = [torch.tensor(x, device=device) for x in transformed_targets]
    replicate_scores = [[] for _ in target_tests]
    replicate_metadata = []

    for seed in seeds:
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = torch.nn.Sequential(
            torch.nn.Linear(x_train.shape[1], width),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(width, 1),
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        best_validation = float("-inf")
        best_epoch = 0
        best_state = None
        stale = 0
        for epoch in range(maximum_epochs):
            model.train()
            order = torch.randperm(len(train_tensor), generator=generator).to(device)
            for start in range(0, len(order), 64):
                index = order[start : start + 64]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(train_tensor[index]).squeeze(1), train_labels[index])
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                validation_scores = model(validation_tensor).squeeze(1).float().cpu().numpy()
            validation_auroc = float(roc_auc_score(labels[validation], validation_scores))
            if validation_auroc > best_validation + 1e-5:
                best_validation = validation_auroc
                best_epoch = epoch + 1
                best_state = deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break
        model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            for target_index, tensor in enumerate(target_tensors):
                replicate_scores[target_index].append(
                    model(tensor).squeeze(1).float().cpu().numpy()
                )
        replicate_metadata.append(
            {"seed": seed, "best_epoch": best_epoch, "validation_auroc": best_validation}
        )
    mean_scores = [np.mean(np.stack(scores), axis=0) for scores in replicate_scores]
    return mean_scores, replicate_scores, replicate_metadata, device


def grouped_bootstrap(labels, groups, scores, samples, seed):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    base_aurocs = []
    target_aurocs = [[] for _ in scores]
    deltas = [[] for _ in scores]
    for _ in range(samples):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        index = np.concatenate([group_indices[group] for group in sampled])
        base = roc_auc_score(labels[index], scores[0][index])
        base_aurocs.append(base)
        for target_index, target_score in enumerate(scores):
            target = roc_auc_score(labels[index], target_score[index])
            target_aurocs[target_index].append(target)
            deltas[target_index].append(target - base)
    output = []
    for target_index in range(len(scores)):
        output.append(
            {
                "checkpoint": CHECKPOINTS[target_index],
                "auroc_ci": np.quantile(target_aurocs[target_index], [0.025, 0.975]).tolist(),
                "delta_vs_pre_ci": np.quantile(deltas[target_index], [0.025, 0.975]).tolist(),
                "p_delta_below_zero": float(np.mean(np.asarray(deltas[target_index]) < 0)),
            }
        )
    return output


def analyze_task(root: Path, task: str, mlp_replicates: int, bootstrap_samples: int):
    metadata, activations, labels, splits, groups = load_task(root, task)
    train, validation, test = splits == "train", splits == "validation", splits == "test"
    selected_layer, selected_c, candidates = select_layer_and_c(
        activations, labels, train, validation
    )
    print(f"{task}: selected layer={selected_layer}, C={selected_c}", flush=True)
    test_labels = labels[test]
    test_groups = groups[test]
    transfer_rows = []
    primary_scores = {}

    # Logistic and mass-mean full checkpoint-to-checkpoint matrices.
    for source_index, source in enumerate(CHECKPOINTS):
        x_source_train = np.asarray(
            activations[source_index, train, selected_layer], dtype=np.float32
        )
        scaler, logistic = fit_logistic(x_source_train, labels[train], selected_c)
        for target_index, target in enumerate(CHECKPOINTS):
            x_target_test = np.asarray(
                activations[target_index, test, selected_layer], dtype=np.float32
            )
            logistic_score = logistic.decision_function(scaler.transform(x_target_test))
            mass_score = mass_mean(x_source_train, labels[train], x_target_test)
            for architecture, score in (("logistic", logistic_score), ("mass_mean", mass_score)):
                transfer_rows.append(
                    {
                        "architecture": architecture,
                        "source_checkpoint": source,
                        "target_checkpoint": target,
                        "auroc": float(roc_auc_score(test_labels, score)),
                    }
                )
                if source == "pre":
                    primary_scores.setdefault(architecture, []).append(score)

    # Layerwise frozen pre-IFT logistic transfer.
    layerwise = []
    for layer in range(activations.shape[2]):
        layer_candidates = [row for row in candidates if row["layer"] == layer]
        layer_c = max(layer_candidates, key=lambda row: (row["validation_auroc"], -row["C"]))["C"]
        x_train = np.asarray(activations[0, train, layer], dtype=np.float32)
        scaler, model = fit_logistic(x_train, labels[train], layer_c)
        for target_index, target in enumerate(CHECKPOINTS):
            x_test = np.asarray(activations[target_index, test, layer], dtype=np.float32)
            score = model.decision_function(scaler.transform(x_test))
            layerwise.append(
                {"layer": layer, "target_checkpoint": target, "C": layer_c, "auroc": float(roc_auc_score(test_labels, score))}
            )

    # MLP full transfer matrices; average logits across deterministic replicates.
    mlp_details = {}
    seeds = [50_045 + offset for offset in range(mlp_replicates)]
    target_tests = [
        np.asarray(activations[index, test, selected_layer], dtype=np.float32)
        for index in range(len(CHECKPOINTS))
    ]
    for source_index, source in enumerate(CHECKPOINTS):
        x_source = np.asarray(activations[source_index, :, selected_layer], dtype=np.float32)
        mean_scores, replicate_scores, replicate_metadata, device = fit_mlp_source(
            x_source, labels, train, validation, target_tests, seeds
        )
        mlp_details[source] = {"replicates": replicate_metadata, "device": device}
        for target_index, target in enumerate(CHECKPOINTS):
            replicate_aurocs = [
                float(roc_auc_score(test_labels, scores))
                for scores in replicate_scores[target_index]
            ]
            transfer_rows.append(
                {
                    "architecture": "shallow_mlp",
                    "source_checkpoint": source,
                    "target_checkpoint": target,
                    "auroc": float(roc_auc_score(test_labels, mean_scores[target_index])),
                    "replicate_mean_auroc": float(np.mean(replicate_aurocs)),
                    "replicate_min_auroc": float(np.min(replicate_aurocs)),
                    "replicate_max_auroc": float(np.max(replicate_aurocs)),
                }
            )
        if source == "pre":
            primary_scores["shallow_mlp"] = mean_scores

    bootstraps = {}
    for architecture, scores in primary_scores.items():
        bootstraps[architecture] = grouped_bootstrap(
            test_labels,
            test_groups,
            scores,
            bootstrap_samples,
            seed=42 + sum(map(ord, task + architecture)),
        )

    output_dir = root / task
    with (output_dir / "transfer_matrix.csv").open("w", newline="") as handle:
        fields = sorted({key for row in transfer_rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(transfer_rows)
    with (output_dir / "layerwise_frozen_logistic.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(layerwise[0]))
        writer.writeheader()
        writer.writerows(layerwise)
    summary = {
        "task": task,
        "examples": len(labels),
        "test_groups": int(len(np.unique(test_groups))),
        "selected_layer": selected_layer,
        "selected_C": selected_c,
        "selection_rule": "pre-IFT validation only",
        "checkpoints": list(CHECKPOINTS),
        "primary_frozen_pre_transfer": {
            architecture: {
                checkpoint: float(roc_auc_score(test_labels, scores[index]))
                for index, checkpoint in enumerate(CHECKPOINTS)
            }
            for architecture, scores in primary_scores.items()
        },
        "grouped_bootstrap": bootstraps,
        "mlp": {"width": 16, "replicate_seeds": seeds, "details": mlp_details},
        "activation_metadata": metadata,
    }
    np.savez_compressed(
        output_dir / "frozen_pre_scores.npz",
        labels=test_labels,
        groups=test_groups,
        example_ids=np.asarray(metadata["axes"]["example_id"])[test],
        **{
            f"{architecture}__{checkpoint}": np.asarray(scores[index], dtype=np.float32)
            for architecture, scores in primary_scores.items()
            for index, checkpoint in enumerate(CHECKPOINTS)
        },
    )
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["primary_frozen_pre_transfer"], indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    workspace = Path(__file__).resolve().parents[2]
    parser.add_argument("--tasks", nargs="+", choices=["counterfact", "openbookqa"], default=["counterfact", "openbookqa"])
    parser.add_argument("--root", type=Path, default=workspace / "ift_reproduction" / "artifacts" / "probe_transfer")
    parser.add_argument("--mlp-replicates", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()
    for task in args.tasks:
        analyze_task(args.root, task, args.mlp_replicates, args.bootstrap_samples)


if __name__ == "__main__":
    main()
