from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from .analysis_utils import (
    decision_scores,
    fit_logistic,
    flatten_train,
    load_experiment,
    mean_over_paraphrases,
)
from .common import (
    artifact_identity,
    load_config,
    metadata_path,
    resolve,
    update_manifest,
    write_json,
)


def save_npz(path: Path, identity: dict[str, str], **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        from .common import assert_compatible

        assert_compatible(path, identity)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    temporary.replace(path)
    metadata_path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def fit(config_path: str, dataset_name: str | None, position: str, smoke_test: bool) -> None:
    config, root = load_config(config_path)
    identity = artifact_identity(config)
    dataset_name = dataset_name or config["datasets"]["primary"]
    experiment = load_experiment(config, root, dataset_name, position, smoke_test)
    activations = experiment["activations"]
    labels = experiment["labels"]
    splits = experiment["splits"]
    neutral_index = experiment["conditions"].index("neutral")
    train_mask = splits == "train"
    validation_mask = splits == "validation"
    c_grid = [float(value) for value in config["probe"]["c_grid"]]
    max_iter = int(config["probe"]["max_iter"])
    n_layers = activations.shape[3]
    table: list[dict[str, float | int]] = []
    layer_models: list[tuple[Any, Any, float, float]] = []

    for layer in range(n_layers):
        x_train, y_train = flatten_train(
            activations, labels, train_mask, neutral_index, layer
        )
        best: tuple[float, float, Any, Any] | None = None
        for c_value in c_grid:
            scaler, model = fit_logistic(x_train, y_train, c_value, max_iter)
            scores = decision_scores(
                activations,
                validation_mask,
                neutral_index,
                layer,
                scaler,
                model,
            )
            auroc = float(
                roc_auc_score(labels[validation_mask], mean_over_paraphrases(scores))
            )
            table.append({"layer": layer, "C": c_value, "validation_auroc": auroc})
            candidate = (auroc, -c_value, scaler, model)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        assert best is not None
        layer_models.append((best[2], best[3], -best[1], best[0]))

    selected_layer = int(np.argmax([entry[3] for entry in layer_models]))
    selected_scaler, selected_model, selected_c, selected_auroc = layer_models[selected_layer]
    suffix = f"{dataset_name}_smoke" if smoke_test else dataset_name
    metrics_dir = resolve(root, config["paths"]["metrics_dir"])
    model_path = metrics_dir / f"{suffix}_{position}_neutral_probe.npz"
    save_npz(
        model_path,
        identity,
        selected_layer=np.asarray(selected_layer),
        selected_c=np.asarray(selected_c),
        validation_auroc=np.asarray(selected_auroc),
        mean=selected_scaler.mean_,
        scale=selected_scaler.scale_,
        coefficient=selected_model.coef_[0],
        intercept=selected_model.intercept_[0],
        layer_mean=np.stack([entry[0].mean_ for entry in layer_models]),
        layer_scale=np.stack([entry[0].scale_ for entry in layer_models]),
        layer_coefficient=np.stack([entry[1].coef_[0] for entry in layer_models]),
        layer_intercept=np.asarray([entry[1].intercept_[0] for entry in layer_models]),
        layer_c=np.asarray([entry[2] for entry in layer_models]),
        layer_validation_auroc=np.asarray([entry[3] for entry in layer_models]),
    )
    selection_path = metrics_dir / f"{suffix}_{position}_layer_selection.csv"
    if selection_path.exists():
        from .common import assert_compatible

        assert_compatible(selection_path, identity)
    with selection_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["layer", "C", "validation_auroc"])
        writer.writeheader()
        writer.writerows(table)
    metadata_path(selection_path).write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n"
    )
    summary = {
        "dataset": dataset_name,
        "position": position,
        "selected_layer": selected_layer,
        "selected_C": selected_c,
        "neutral_validation_auroc": selected_auroc,
        "selection_data": "neutral/validation only",
        "probe_training_data": "neutral/train only",
    }
    write_json(
        metrics_dir / f"{suffix}_{position}_probe_selection.json", summary, identity
    )
    update_manifest(config, root, {f"probe_{suffix}_{position}": summary})
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset")
    parser.add_argument(
        "--position", choices=["statement_last", "prompt_last"], default="statement_last"
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    fit(args.config, args.dataset, args.position, args.smoke_test)


if __name__ == "__main__":
    main()
