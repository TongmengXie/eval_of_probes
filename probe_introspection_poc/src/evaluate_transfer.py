from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from .analysis_utils import (
    best_balanced_accuracy_threshold,
    classification_metrics,
    cosine,
    decision_scores,
    fit_logistic,
    flatten_train,
    load_experiment,
    mean_over_paraphrases,
    scaler_model_from_arrays,
)
from .common import (
    artifact_identity,
    assert_compatible,
    load_config,
    metadata_path,
    resolve,
    update_manifest,
    write_json,
)


def select_condition_probe(
    activations: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    condition_index: int,
    layer: int,
    c_grid: list[float],
    max_iter: int,
) -> tuple[Any, Any, float, float]:
    train_mask = splits == "train"
    validation_mask = splits == "validation"
    x_train, y_train = flatten_train(
        activations, labels, train_mask, condition_index, layer
    )
    best = None
    for c_value in c_grid:
        scaler, model = fit_logistic(x_train, y_train, c_value, max_iter)
        scores = mean_over_paraphrases(
            decision_scores(
                activations,
                validation_mask,
                condition_index,
                layer,
                scaler,
                model,
            )
        )
        auroc = float(roc_auc_score(labels[validation_mask], scores))
        if best is None or (auroc, -c_value) > (best[0], -best[1]):
            best = (auroc, c_value, scaler, model)
    assert best is not None
    return best[2], best[3], best[1], best[0]


def mass_mean_direction(
    activations: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    condition_index: int,
    layer: int,
) -> np.ndarray:
    values, repeated = flatten_train(
        activations, labels, mask, condition_index, layer
    )
    return values[repeated == 1].mean(axis=0) - values[repeated == 0].mean(axis=0)


def project_scores(
    activations: np.ndarray,
    mask: np.ndarray,
    condition_index: int,
    layer: int,
    direction: np.ndarray,
) -> np.ndarray:
    values = np.asarray(
        activations[mask, condition_index, :, layer, :], dtype=np.float32
    )
    return values @ direction


def write_csv(path: Path, rows: list[dict[str, Any]], identity: dict[str, str]) -> None:
    if path.exists():
        assert_compatible(path, identity)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata_path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def evaluate(
    config_path: str, dataset_name: str | None, position: str, smoke_test: bool
) -> None:
    config, root = load_config(config_path)
    identity = artifact_identity(config)
    dataset_name = dataset_name or config["datasets"]["primary"]
    experiment = load_experiment(config, root, dataset_name, position, smoke_test)
    activations = experiment["activations"]
    behavior = np.asarray(experiment["behavior"], dtype=np.float32)
    labels = experiment["labels"]
    splits = experiment["splits"]
    groups = experiment["groups"]
    example_ids = experiment["example_ids"]
    conditions = experiment["conditions"]
    train_mask = splits == "train"
    validation_mask = splits == "validation"
    test_mask = splits == "test"
    suffix = f"{dataset_name}_smoke" if smoke_test else dataset_name
    metrics_dir = resolve(root, config["paths"]["metrics_dir"])
    probe_path = metrics_dir / f"{suffix}_{position}_neutral_probe.npz"
    fitted = np.load(probe_path)
    selected_layer = int(fitted["selected_layer"])
    selected_scaler, selected_model = scaler_model_from_arrays(
        fitted["mean"],
        fitted["scale"],
        fitted["coefficient"],
        float(fitted["intercept"]),
    )
    ece_bins = int(config["probe"]["ece_bins"])
    neutral_index = conditions.index("neutral")
    neutral_validation_scores = mean_over_paraphrases(
        decision_scores(
            activations,
            validation_mask,
            neutral_index,
            selected_layer,
            selected_scaler,
            selected_model,
        )
    )
    fixed_threshold = best_balanced_accuracy_threshold(
        labels[validation_mask], neutral_validation_scores
    )

    fixed_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(conditions):
        scores = decision_scores(
            activations,
            test_mask,
            condition_index,
            selected_layer,
            selected_scaler,
            selected_model,
        )
        aggregate = classification_metrics(
            labels[test_mask],
            mean_over_paraphrases(scores),
            fixed_threshold,
            ece_bins,
        )
        fixed_rows.append({"condition": condition, "paraphrase_id": "mean", **aggregate})
        for paraphrase_axis, paraphrase_id in enumerate(experiment["paraphrases"]):
            metrics = classification_metrics(
                labels[test_mask],
                scores[:, paraphrase_axis],
                fixed_threshold,
                ece_bins,
            )
            fixed_rows.append(
                {
                    "condition": condition,
                    "paraphrase_id": paraphrase_id,
                    **metrics,
                }
            )
            for local_index, global_index in enumerate(np.flatnonzero(test_mask)):
                prediction_rows.append(
                    {
                        "example_id": example_ids[global_index],
                        "group_id": groups[global_index],
                        "label": int(labels[global_index]),
                        "condition": condition,
                        "paraphrase_id": paraphrase_id,
                        "score": float(scores[local_index, paraphrase_axis]),
                    }
                )

    c_grid = [float(value) for value in config["probe"]["c_grid"]]
    max_iter = int(config["probe"]["max_iter"])
    condition_models: dict[str, tuple[Any, Any, float, float]] = {}
    within_rows: list[dict[str, Any]] = []
    transfer_matrix: dict[str, dict[str, float]] = {}
    for train_index, train_condition in enumerate(conditions):
        scaler, model, selected_c, validation_auroc = select_condition_probe(
            activations,
            labels,
            splits,
            train_index,
            selected_layer,
            c_grid,
            max_iter,
        )
        condition_models[train_condition] = (scaler, model, selected_c, validation_auroc)
        transfer_matrix[train_condition] = {}
        for test_index, test_condition in enumerate(conditions):
            score = mean_over_paraphrases(
                decision_scores(
                    activations,
                    test_mask,
                    test_index,
                    selected_layer,
                    scaler,
                    model,
                )
            )
            transfer_matrix[train_condition][test_condition] = float(
                roc_auc_score(labels[test_mask], score)
            )
        within_rows.append(
            {
                "condition": train_condition,
                "C": selected_c,
                "validation_auroc": validation_auroc,
                "test_auroc": transfer_matrix[train_condition][train_condition],
            }
        )

    neutral_direction = mass_mean_direction(
        activations, labels, train_mask, neutral_index, selected_layer
    )
    neutral_mm_validation = mean_over_paraphrases(
        project_scores(
            activations,
            validation_mask,
            neutral_index,
            selected_layer,
            neutral_direction,
        )
    )
    mm_threshold = best_balanced_accuracy_threshold(
        labels[validation_mask], neutral_mm_validation
    )
    mass_mean_rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(conditions):
        fixed_score = mean_over_paraphrases(
            project_scores(
                activations,
                test_mask,
                condition_index,
                selected_layer,
                neutral_direction,
            )
        )
        own_direction = mass_mean_direction(
            activations, labels, train_mask, condition_index, selected_layer
        )
        own_validation = mean_over_paraphrases(
            project_scores(
                activations,
                validation_mask,
                condition_index,
                selected_layer,
                own_direction,
            )
        )
        own_threshold = best_balanced_accuracy_threshold(
            labels[validation_mask], own_validation
        )
        own_score = mean_over_paraphrases(
            project_scores(
                activations,
                test_mask,
                condition_index,
                selected_layer,
                own_direction,
            )
        )
        mass_mean_rows.append(
            {
                "condition": condition,
                "fixed_neutral_auroc": classification_metrics(
                    labels[test_mask], fixed_score, mm_threshold, ece_bins
                )["auroc"],
                "within_condition_auroc": classification_metrics(
                    labels[test_mask], own_score, own_threshold, ece_bins
                )["auroc"],
            }
        )

    behavior_rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(conditions):
        scores = behavior[test_mask, condition_index, :]
        aggregate = classification_metrics(
            labels[test_mask], mean_over_paraphrases(scores), 0.0, ece_bins
        )
        behavior_rows.append(
            {"condition": condition, "paraphrase_id": "mean", **aggregate}
        )
        for paraphrase_axis, paraphrase_id in enumerate(experiment["paraphrases"]):
            metrics = classification_metrics(
                labels[test_mask], scores[:, paraphrase_axis], 0.0, ece_bins
            )
            behavior_rows.append(
                {"condition": condition, "paraphrase_id": paraphrase_id, **metrics}
            )

    # Layerwise neutral-trained transfer. Each layer/C was selected on neutral validation.
    layerwise_rows: list[dict[str, Any]] = []
    for layer in range(activations.shape[3]):
        scaler, model = scaler_model_from_arrays(
            fitted["layer_mean"][layer],
            fitted["layer_scale"][layer],
            fitted["layer_coefficient"][layer],
            float(fitted["layer_intercept"][layer]),
        )
        for condition_index, condition in enumerate(conditions):
            scores = mean_over_paraphrases(
                decision_scores(
                    activations,
                    test_mask,
                    condition_index,
                    layer,
                    scaler,
                    model,
                )
            )
            layerwise_rows.append(
                {
                    "layer": layer,
                    "condition": condition,
                    "test_auroc": float(roc_auc_score(labels[test_mask], scores)),
                    "selected_layer": layer == selected_layer,
                }
            )

    # Test-set geometry diagnostics at the preselected layer.
    means: dict[str, dict[int, np.ndarray]] = {}
    directions: dict[str, np.ndarray] = {}
    geometry_rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(conditions):
        values = np.asarray(
            activations[test_mask, condition_index, :, selected_layer, :],
            dtype=np.float32,
        ).mean(axis=1)
        condition_labels = labels[test_mask]
        means[condition] = {
            value: values[condition_labels == value].mean(axis=0) for value in (0, 1)
        }
        direction = means[condition][1] - means[condition][0]
        directions[condition] = direction
        unit = direction / max(np.linalg.norm(direction), np.finfo(np.float32).eps)
        projections = values @ unit
        class_0 = projections[condition_labels == 0]
        class_1 = projections[condition_labels == 1]
        pooled = np.sqrt((class_0.var(ddof=1) + class_1.var(ddof=1)) / 2)
        geometry_rows.append(
            {
                "condition": condition,
                "cosine_with_neutral": cosine(direction, directions.get("neutral", direction)),
                "class_0_displacement": float(
                    np.linalg.norm(means[condition][0] - means["neutral"][0])
                )
                if "neutral" in means
                else 0.0,
                "class_1_displacement": float(
                    np.linalg.norm(means[condition][1] - means["neutral"][1])
                )
                if "neutral" in means
                else 0.0,
                "standardized_mean_separation": float(
                    (class_1.mean() - class_0.mean()) / pooled
                )
                if pooled
                else float("nan"),
            }
        )
    cosine_matrix = {
        left: {right: cosine(directions[left], directions[right]) for right in conditions}
        for left in conditions
    }

    outputs = {
        "dataset": dataset_name,
        "position": position,
        "selected_layer": selected_layer,
        "fixed_threshold_neutral_validation": fixed_threshold,
        "fixed_probe": fixed_rows,
        "within_condition": within_rows,
        "cross_condition_transfer": transfer_matrix,
        "mass_mean": mass_mean_rows,
        "behavior": behavior_rows,
        "geometry": geometry_rows,
        "truth_direction_cosine": cosine_matrix,
    }
    output_path = metrics_dir / f"{suffix}_{position}_evaluation.json"
    write_json(output_path, outputs, identity)
    write_csv(
        metrics_dir / f"{suffix}_{position}_fixed_probe.csv", fixed_rows, identity
    )
    write_csv(
        metrics_dir / f"{suffix}_{position}_within_condition.csv", within_rows, identity
    )
    write_csv(
        metrics_dir / f"{suffix}_{position}_behavior.csv", behavior_rows, identity
    )
    write_csv(
        metrics_dir / f"{suffix}_{position}_layerwise.csv", layerwise_rows, identity
    )
    write_csv(
        metrics_dir / f"{suffix}_{position}_geometry.csv", geometry_rows, identity
    )
    write_csv(
        metrics_dir / f"{suffix}_{position}_predictions.csv", prediction_rows, identity
    )
    transfer_rows = [
        {
            "train_condition": train,
            **{f"test_{test}": transfer_matrix[train][test] for test in conditions},
        }
        for train in conditions
    ]
    cosine_rows = [
        {
            "condition": left,
            **{f"cosine_{right}": cosine_matrix[left][right] for right in conditions},
        }
        for left in conditions
    ]
    write_csv(
        metrics_dir / f"{suffix}_{position}_transfer_matrix.csv",
        transfer_rows,
        identity,
    )
    write_csv(
        metrics_dir / f"{suffix}_{position}_truth_direction_cosine.csv",
        cosine_rows,
        identity,
    )
    update_manifest(
        config,
        root,
        {
            f"evaluation_{suffix}_{position}": {
                "path": str(output_path.relative_to(root)),
                "selected_layer": selected_layer,
            }
        },
    )
    print(json.dumps(outputs, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset")
    parser.add_argument(
        "--position", choices=["statement_last", "prompt_last"], default="statement_last"
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    evaluate(args.config, args.dataset, args.position, args.smoke_test)


if __name__ == "__main__":
    main()
