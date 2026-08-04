from __future__ import annotations

import argparse
import json
from copy import deepcopy
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .analysis_utils import load_experiment
from .common import artifact_identity, load_config, resolve, write_json


def fit_one_seed(
    activations: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    conditions: list[str],
    layer: int,
    seed: int,
    maximum_epochs: int = 180,
    patience: int = 20,
) -> dict[str, Any]:
    import torch

    train = splits == "train"
    validation = splits == "validation"
    test = splits == "test"
    neutral = conditions.index("neutral")
    train_values = np.asarray(
        activations[train, neutral, :, layer, :], dtype=np.float32
    )
    validation_values = np.asarray(
        activations[validation, neutral, :, layer, :], dtype=np.float32
    )
    x_train = train_values.reshape(-1, train_values.shape[-1])
    y_train = np.repeat(labels[train], train_values.shape[1])
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_validation = scaler.transform(
        validation_values.reshape(-1, validation_values.shape[-1])
    ).astype(np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(x_train.shape[1], 16),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(16, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-2
    )
    loss_function = torch.nn.BCEWithLogitsLoss()
    x_train_tensor = torch.tensor(x_train, device=device)
    y_train_tensor = torch.tensor(y_train.astype(np.float32), device=device)
    x_validation_tensor = torch.tensor(x_validation, device=device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    best_validation = float("-inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    stale = 0

    for epoch in range(maximum_epochs):
        model.train()
        ordering = torch.randperm(
            len(x_train_tensor), generator=generator
        ).to(device)
        for start in range(0, len(ordering), 128):
            index = ordering[start : start + 128]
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
        validation_scores = validation_scores.reshape(
            validation_values.shape[:2]
        ).mean(axis=1)
        validation_auroc = float(
            roc_auc_score(labels[validation], validation_scores)
        )
        if validation_auroc > best_validation + 1e-5:
            best_validation = validation_auroc
            best_epoch = epoch + 1
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    condition_aurocs: dict[str, float] = {}
    with torch.inference_mode():
        for condition_index, condition in enumerate(conditions):
            values = np.asarray(
                activations[test, condition_index, :, layer, :],
                dtype=np.float32,
            )
            transformed = scaler.transform(
                values.reshape(-1, values.shape[-1])
            ).astype(np.float32)
            scores = (
                model(torch.tensor(transformed, device=device))
                .squeeze(1)
                .float()
                .cpu()
                .numpy()
                .reshape(values.shape[:2])
                .mean(axis=1)
            )
            condition_aurocs[condition] = float(
                roc_auc_score(labels[test], scores)
            )
    return {
        "seed": seed,
        "device": device,
        "best_epoch": best_epoch,
        "neutral_validation_auroc": best_validation,
        "condition_test_auroc": condition_aurocs,
        "primary_delta": (
            condition_aurocs["introspect"]
            - condition_aurocs["length_control"]
        ),
    }


def run(
    config_path: str,
    dataset: str,
    position: str,
    replicates: int,
) -> dict[str, Any]:
    config, root = load_config(config_path)
    experiment = load_experiment(
        config, root, dataset, position, smoke_test=False
    )
    metrics_dir = resolve(root, config["paths"]["metrics_dir"])
    evaluation = json.loads(
        (
            metrics_dir
            / f"{dataset}_{position}_evaluation.json"
        ).read_text()
    )
    layer = int(evaluation["selected_layer"])
    seeds = [
        int(config["seed"]) + 60_003 + offset
        for offset in range(replicates)
    ]
    mlp_results = [
        fit_one_seed(
            experiment["activations"],
            experiment["labels"],
            experiment["splits"],
            experiment["conditions"],
            layer,
            seed,
        )
        for seed in seeds
    ]
    aggregate: dict[str, dict[str, float | list[float]]] = {}
    for condition in experiment["conditions"]:
        values = np.asarray(
            [
                result["condition_test_auroc"][condition]
                for result in mlp_results
            ]
        )
        aggregate[condition] = {
            "mean_auroc": float(values.mean()),
            "range": [float(values.min()), float(values.max())],
        }
    deltas = np.asarray([result["primary_delta"] for result in mlp_results])
    logistic = {
        item["condition"]: item["auroc"]
        for item in evaluation["fixed_probe"]
        if item["paraphrase_id"] == "mean"
    }
    mass_mean = {
        item["condition"]: item["fixed_neutral_auroc"]
        for item in evaluation["mass_mean"]
    }
    summary = {
        "dataset": dataset,
        "position": position,
        "shared_frozen_layer": layer,
        "architecture_comparison": {
            "l2_logistic": {
                "condition_test_auroc": logistic,
                "primary_delta": (
                    logistic["introspect"] - logistic["length_control"]
                ),
            },
            "mass_mean": {
                "condition_test_auroc": mass_mean,
                "primary_delta": (
                    mass_mean["introspect"]
                    - mass_mean["length_control"]
                ),
            },
            "shallow_mlp": {
                "hidden_width": 16,
                "activation": "ReLU",
                "dropout": 0.2,
                "weight_decay": 1e-2,
                "early_stopping": (
                    "neutral group-held-out validation, mean over paraphrases"
                ),
                "replicates": mlp_results,
                "aggregate_condition_test_auroc": aggregate,
                "mean_primary_delta": float(deltas.mean()),
                "primary_delta_range": [
                    float(deltas.min()),
                    float(deltas.max()),
                ],
                "replicates_with_negative_delta": int((deltas < 0).sum()),
            },
        },
        "interpretation_scope": (
            "The primary inferential result remains the preregistered grouped "
            "bootstrap for L2 logistic regression; MLP seeds are a robustness "
            "analysis, not independent statistical replicates."
        ),
    }
    output = (
        metrics_dir
        / f"{dataset}_{position}_probe_architecture_transfer.json"
    )
    write_json(output, summary, artifact_identity(config))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", default="counterfact")
    parser.add_argument("--position", default="statement_last")
    parser.add_argument("--replicates", type=int, default=5)
    args = parser.parse_args()
    run(
        args.config,
        args.dataset,
        args.position,
        args.replicates,
    )


if __name__ == "__main__":
    main()
