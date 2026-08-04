from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from .common import resolve


CONDITIONS = ["neutral", "deliberate", "length_control", "introspect"]


def activation_base(
    config: dict[str, Any], root: Path, dataset: str, smoke_test: bool
) -> Path:
    suffix = f"{dataset}_smoke" if smoke_test else dataset
    return resolve(root, config["paths"]["activation_dir"]) / suffix


def load_experiment(
    config: dict[str, Any],
    root: Path,
    dataset: str,
    position: str,
    smoke_test: bool,
) -> dict[str, Any]:
    base = activation_base(config, root, dataset, smoke_test)
    metadata = json.loads((base / "metadata.json").read_text())
    if not metadata.get("complete"):
        raise RuntimeError(f"Extraction is incomplete: {base}")
    activations = np.load(base / f"{position}.npy", mmap_mode="r")
    behavior = np.load(base / "behavior_score.npy", mmap_mode="r")
    processed = resolve(root, config["paths"]["processed_dir"]) / f"{dataset}.csv"
    rows = list(csv.DictReader(processed.open(newline="", encoding="utf-8")))
    by_id = {row["example_id"]: row for row in rows}
    ordered = [by_id[example_id] for example_id in metadata["axes"]["example_id"]]
    return {
        "base": base,
        "metadata": metadata,
        "activations": activations,
        "behavior": behavior,
        "rows": ordered,
        "labels": np.asarray([int(row["label"]) for row in ordered], dtype=np.int64),
        "splits": np.asarray([row["split"] for row in ordered]),
        "groups": np.asarray([row["group_id"] for row in ordered]),
        "example_ids": np.asarray(metadata["axes"]["example_id"]),
        "conditions": list(metadata["axes"]["condition"]),
        "paraphrases": list(metadata["axes"]["paraphrase_id"]),
    }


def flatten_train(
    activations: np.ndarray,
    labels: np.ndarray,
    example_mask: np.ndarray,
    condition_index: int,
    layer: int,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(activations[example_mask, condition_index, :, layer, :], dtype=np.float32)
    repetitions = selected.shape[1]
    return selected.reshape(-1, selected.shape[-1]), np.repeat(labels[example_mask], repetitions)


def fit_logistic(
    x: np.ndarray, y: np.ndarray, c_value: float, max_iter: int
) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    transformed = scaler.fit_transform(x)
    model = LogisticRegression(
        C=c_value,
        penalty="l2",
        solver="liblinear",
        max_iter=max_iter,
        random_state=0,
    )
    model.fit(transformed, y)
    return scaler, model


def decision_scores(
    activations: np.ndarray,
    example_mask: np.ndarray,
    condition_index: int,
    layer: int,
    scaler: StandardScaler,
    model: LogisticRegression,
) -> np.ndarray:
    values = np.asarray(
        activations[example_mask, condition_index, :, layer, :], dtype=np.float32
    )
    flat = values.reshape(-1, values.shape[-1])
    scores = model.decision_function(scaler.transform(flat))
    return scores.reshape(values.shape[0], values.shape[1])


def scaler_model_from_arrays(
    mean: np.ndarray,
    scale: np.ndarray,
    coefficient: np.ndarray,
    intercept: float,
) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(mean)
    scaler.scale_ = np.asarray(scale)
    scaler.var_ = scaler.scale_**2
    scaler.n_features_in_ = len(scaler.mean_)
    model = LogisticRegression()
    model.coef_ = np.asarray(coefficient).reshape(1, -1)
    model.intercept_ = np.asarray([intercept])
    model.classes_ = np.asarray([0, 1])
    model.n_features_in_ = model.coef_.shape[1]
    return scaler, model


def sigmoid(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    return np.where(
        scores >= 0,
        1.0 / (1.0 + np.exp(-scores)),
        np.exp(scores) / (1.0 + np.exp(scores)),
    )


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        include = (probabilities >= lower) & (
            probabilities <= upper if upper == 1.0 else probabilities < upper
        )
        if include.any():
            confidence = probabilities[include].mean()
            accuracy = labels[include].mean()
            result += include.mean() * abs(confidence - accuracy)
    return float(result)


def classification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.0,
    ece_bins: int = 10,
) -> dict[str, float]:
    probabilities = sigmoid(scores)
    predictions = (scores >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "ece": expected_calibration_error(labels, probabilities, ece_bins),
    }


def best_balanced_accuracy_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(scores)
    if len(candidates) > 1000:
        candidates = np.quantile(candidates, np.linspace(0, 1, 1001))
    values = [balanced_accuracy_score(labels, scores >= threshold) for threshold in candidates]
    return float(candidates[int(np.argmax(values))])


def mean_over_paraphrases(scores: np.ndarray) -> np.ndarray:
    return np.asarray(scores).mean(axis=1)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator else float("nan")

