from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .common import load_config, resolve, write_json
from .screen_counterfact import _identity


def mass_mean_scores(
    x_train: np.ndarray, y_train: np.ndarray, x_evaluation: np.ndarray
) -> np.ndarray:
    mean_true = x_train[y_train == 1].mean(axis=0)
    mean_false = x_train[y_train == 0].mean(axis=0)
    direction = mean_true - mean_false
    midpoint = 0.5 * (mean_true + mean_false)
    return (x_evaluation - midpoint) @ direction


def fit_mlp_replicates(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seeds: list[int],
    width: int = 16,
    maximum_epochs: int = 250,
    patience: int = 25,
) -> tuple[list[dict[str, Any]], str]:
    import torch

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    validation_scaled = scaler.transform(x_validation).astype(np.float32)
    test_scaled = scaler.transform(x_test).astype(np.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_train_tensor = torch.tensor(train_scaled, device=device)
    y_train_tensor = torch.tensor(y_train.astype(np.float32), device=device)
    x_validation_tensor = torch.tensor(validation_scaled, device=device)
    x_test_tensor = torch.tensor(test_scaled, device=device)
    results: list[dict[str, Any]] = []

    for seed in seeds:
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = torch.nn.Sequential(
            torch.nn.Linear(train_scaled.shape[1], width),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(width, 1),
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=3e-4, weight_decay=1e-2
        )
        loss_function = torch.nn.BCEWithLogitsLoss()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        best_validation = float("-inf")
        best_epoch = 0
        best_state: dict[str, Any] | None = None
        stale_epochs = 0

        for epoch in range(maximum_epochs):
            model.train()
            ordering = torch.randperm(
                len(x_train_tensor), generator=generator
            ).to(device)
            for start in range(0, len(ordering), 64):
                index = ordering[start : start + 64]
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_train_tensor[index]).squeeze(1)
                loss = loss_function(logits, y_train_tensor[index])
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                validation_scores = (
                    model(x_validation_tensor).squeeze(1).float().cpu().numpy()
                )
            validation_auroc = float(
                roc_auc_score(y_validation, validation_scores)
            )
            if validation_auroc > best_validation + 1e-5:
                best_validation = validation_auroc
                best_epoch = epoch + 1
                best_state = deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= patience:
                break

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            test_scores = model(x_test_tensor).squeeze(1).float().cpu().numpy()
        results.append(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "validation_auroc": best_validation,
                "test_auroc": float(roc_auc_score(y_test, test_scores)),
            }
        )
    return results, device


def run(
    config_path: str,
    task_name: str,
    groups: int,
    mlp_replicates: int,
) -> dict[str, Any]:
    config, root = load_config(config_path)
    metrics_dir = resolve(root, config["paths"]["metrics_dir"])
    screen = json.loads(
        (metrics_dir / f"{task_name}_screen_{groups}.json").read_text()
    )
    selected_layer = int(screen["selected_layer"])
    sample_path = (
        root / "data" / "screening" / task_name / f"sample_{groups}.csv"
    )
    with sample_path.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    rows_by_id = {row["example_id"]: row for row in source_rows}
    base = (
        resolve(root, config["paths"]["activation_dir"])
        / f"{task_name}_screen_{groups}"
    )
    metadata = json.loads((base / "metadata.json").read_text())
    rows = [rows_by_id[item] for item in metadata["axes"]["example_id"]]
    activations = np.load(base / "statement_last.npy", mmap_mode="r")
    labels = np.asarray([int(row["label"]) for row in rows])
    splits = np.asarray([row["split"] for row in rows])
    train = splits == "train"
    validation = splits == "validation"
    test = splits == "test"
    x_train = np.asarray(
        activations[train, selected_layer, :], dtype=np.float32
    )
    x_validation = np.asarray(
        activations[validation, selected_layer, :], dtype=np.float32
    )
    x_test = np.asarray(
        activations[test, selected_layer, :], dtype=np.float32
    )

    mass_validation = mass_mean_scores(x_train, labels[train], x_validation)
    mass_test = mass_mean_scores(x_train, labels[train], x_test)
    seeds = [
        int(config["seed"]) + 50_003 + offset
        for offset in range(mlp_replicates)
    ]
    mlp_results, mlp_device = fit_mlp_replicates(
        x_train,
        labels[train],
        x_validation,
        labels[validation],
        x_test,
        labels[test],
        seeds,
    )
    mlp_test = np.asarray([item["test_auroc"] for item in mlp_results])
    summary = {
        "task": task_name,
        "groups": groups,
        "shared_frozen_layer": selected_layer,
        "layer_selection": "L2 logistic neutral validation; reused unchanged",
        "architectures": {
            "l2_logistic": {
                "validation_auroc": screen["validation_probe_auroc"],
                "test_auroc": screen["test_probe_auroc"],
            },
            "mass_mean": {
                "validation_auroc": float(
                    roc_auc_score(labels[validation], mass_validation)
                ),
                "test_auroc": float(roc_auc_score(labels[test], mass_test)),
            },
            "shallow_mlp": {
                "hidden_width": 16,
                "activation": "ReLU",
                "dropout": 0.2,
                "weight_decay": 1e-2,
                "early_stopping": "external group-held-out validation split",
                "device": mlp_device,
                "replicates": mlp_results,
                "mean_test_auroc": float(mlp_test.mean()),
                "test_auroc_range": [
                    float(mlp_test.min()),
                    float(mlp_test.max()),
                ],
            },
        },
        "interpretation": (
            "Architecture robustness is assessed at one frozen layer to avoid "
            "architecture-specific layer-selection multiplicity."
        ),
    }
    path = metrics_dir / f"{task_name}_screen_{groups}_probe_architectures.json"
    write_json(path, summary, _identity(config, groups, task_name))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--task-name", choices=["counterfact", "openbookqa"], default="counterfact"
    )
    parser.add_argument("--groups", type=int, default=600)
    parser.add_argument("--mlp-replicates", type=int, default=5)
    args = parser.parse_args()
    run(args.config, args.task_name, args.groups, args.mlp_replicates)


if __name__ == "__main__":
    main()
