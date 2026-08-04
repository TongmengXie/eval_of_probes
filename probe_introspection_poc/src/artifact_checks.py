from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .analysis_utils import (
    decision_scores,
    fit_logistic,
    flatten_train,
    load_experiment,
    mean_over_paraphrases,
)
from .common import artifact_identity, load_config, resolve, write_json


def _fit_sparse_logistic(
    x_train: Any,
    y_train: np.ndarray,
    x_validation: Any,
    y_validation: np.ndarray,
    c_grid: list[float],
    max_iter: int,
) -> tuple[LogisticRegression, float, float]:
    best: tuple[float, float, LogisticRegression] | None = None
    for c_value in c_grid:
        model = LogisticRegression(
            C=c_value,
            penalty="l2",
            solver="liblinear",
            max_iter=max_iter,
            random_state=0,
        )
        model.fit(x_train, y_train)
        auroc = float(roc_auc_score(y_validation, model.decision_function(x_validation)))
        candidate = (auroc, -c_value, model)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    assert best is not None
    return best[2], -best[1], best[0]


def _permuted_group_labels(
    labels: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    result = labels.copy()
    for group in np.unique(groups):
        mask = groups == group
        if rng.integers(0, 2):
            result[mask] = 1 - result[mask]
    return result


def run_checks(
    config_path: str,
    dataset: str,
    position: str,
    permutations: int,
    learning_repeats: int,
) -> dict[str, Any]:
    config, root = load_config(config_path)
    experiment = load_experiment(config, root, dataset, position, smoke_test=False)
    activations = experiment["activations"]
    labels = experiment["labels"]
    splits = experiment["splits"]
    groups = experiment["groups"]
    neutral_index = experiment["conditions"].index("neutral")
    train_mask = splits == "train"
    validation_mask = splits == "validation"
    test_mask = splits == "test"
    max_iter = int(config["probe"]["max_iter"])
    c_grid = [float(value) for value in config["probe"]["c_grid"]]

    suffix = f"{dataset}_{position}"
    metrics_dir = resolve(root, config["paths"]["metrics_dir"])
    model_data = np.load(metrics_dir / f"{suffix}_neutral_probe.npz")
    selected_layer = int(model_data["selected_layer"])
    selected_c = float(model_data["selected_c"])

    # A probe fitted to only one wording must generalize to held-out wordings.
    x_train_single = np.asarray(
        activations[train_mask, neutral_index, 0, selected_layer, :], dtype=np.float32
    )
    scaler_single, model_single = fit_logistic(
        x_train_single, labels[train_mask], selected_c, max_iter
    )
    single_paraphrase: list[dict[str, Any]] = []
    for split_name, mask in (("validation", validation_mask), ("test", test_mask)):
        for paraphrase_index, paraphrase_id in enumerate(experiment["paraphrases"]):
            x_eval = np.asarray(
                activations[mask, neutral_index, paraphrase_index, selected_layer, :],
                dtype=np.float32,
            )
            score = model_single.decision_function(scaler_single.transform(x_eval))
            single_paraphrase.append(
                {
                    "split": split_name,
                    "paraphrase_id": paraphrase_id,
                    "used_for_training": paraphrase_index == 0,
                    "auroc": float(roc_auc_score(labels[mask], score)),
                }
            )

    # Text and structured baselines expose task-level lexical/metadata shortcuts.
    statements = np.asarray([row["statement"] for row in experiment["rows"]])
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=30_000
    )
    x_text_train = vectorizer.fit_transform(statements[train_mask])
    x_text_validation = vectorizer.transform(statements[validation_mask])
    x_text_test = vectorizer.transform(statements[test_mask])
    lexical_model, lexical_c, lexical_validation = _fit_sparse_logistic(
        x_text_train,
        labels[train_mask],
        x_text_validation,
        labels[validation_mask],
        c_grid,
        max_iter,
    )
    lexical_test = float(
        roc_auc_score(labels[test_mask], lexical_model.decision_function(x_text_test))
    )

    metadata_records = [
        {"claimed_country": row.get("country", "")} for row in experiment["rows"]
    ]
    metadata_vectorizer = DictVectorizer(sparse=True)
    x_metadata_train = metadata_vectorizer.fit_transform(
        [metadata_records[index] for index in np.flatnonzero(train_mask)]
    )
    x_metadata_validation = metadata_vectorizer.transform(
        [metadata_records[index] for index in np.flatnonzero(validation_mask)]
    )
    x_metadata_test = metadata_vectorizer.transform(
        [metadata_records[index] for index in np.flatnonzero(test_mask)]
    )
    metadata_model, metadata_c, metadata_validation = _fit_sparse_logistic(
        x_metadata_train,
        labels[train_mask],
        x_metadata_validation,
        labels[validation_mask],
        c_grid,
        max_iter,
    )
    metadata_test = float(
        roc_auc_score(
            labels[test_mask], metadata_model.decision_function(x_metadata_test)
        )
    )

    # Randomly swap true/false orientation within every paired group. This preserves
    # class balance and pair structure while breaking the activation-label mapping.
    permutation_aurocs: list[float] = []
    rng = np.random.default_rng(int(config["seed"]) + 10_003)
    for _ in range(permutations):
        permuted = _permuted_group_labels(labels, groups, rng)
        x_train, y_train = flatten_train(
            activations, permuted, train_mask, neutral_index, selected_layer
        )
        scaler, model = fit_logistic(x_train, y_train, selected_c, max_iter)
        scores = decision_scores(
            activations, test_mask, neutral_index, selected_layer, scaler, model
        )
        permutation_aurocs.append(
            float(roc_auc_score(permuted[test_mask], mean_over_paraphrases(scores)))
        )

    fractions = [0.05, 0.1, 0.2, 0.4, 0.8, 1.0]
    train_groups = np.unique(groups[train_mask])
    learning_curve: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(config["seed"]) + 20_003)
    for fraction in fractions:
        count = max(2, int(round(fraction * len(train_groups))))
        for repeat in range(learning_repeats):
            chosen = (
                train_groups
                if count == len(train_groups)
                else rng.choice(train_groups, count, replace=False)
            )
            subset_mask = train_mask & np.isin(groups, chosen)
            x_train, y_train = flatten_train(
                activations, labels, subset_mask, neutral_index, selected_layer
            )
            scaler, model = fit_logistic(x_train, y_train, selected_c, max_iter)
            scores = decision_scores(
                activations, test_mask, neutral_index, selected_layer, scaler, model
            )
            learning_curve.append(
                {
                    "fraction": fraction,
                    "groups": int(count),
                    "repeat": repeat,
                    "test_auroc": float(
                        roc_auc_score(labels[test_mask], mean_over_paraphrases(scores))
                    ),
                }
            )

    held_out_wording = [
        item["auroc"]
        for item in single_paraphrase
        if item["split"] == "test" and not item["used_for_training"]
    ]
    summary: dict[str, Any] = {
        "dataset": dataset,
        "position": position,
        "selected_layer": selected_layer,
        "selected_C": selected_c,
        "single_paraphrase_generalization": single_paraphrase,
        "held_out_wording_test_auroc_range": [
            float(min(held_out_wording)),
            float(max(held_out_wording)),
        ],
        "baselines": {
            "character_3_5gram_tfidf": {
                "selected_C": lexical_c,
                "validation_auroc": lexical_validation,
                "test_auroc": lexical_test,
                "features": int(len(vectorizer.vocabulary_)),
            },
            "claimed_country_one_hot": {
                "selected_C": metadata_c,
                "validation_auroc": metadata_validation,
                "test_auroc": metadata_test,
                "features": int(len(metadata_vectorizer.vocabulary_)),
            },
        },
        "paired_group_label_permutation": {
            "repetitions": permutations,
            "selection": "locked layer and C",
            "test_aurocs": permutation_aurocs,
            "mean": float(np.mean(permutation_aurocs)),
            "range": [float(np.min(permutation_aurocs)), float(np.max(permutation_aurocs))],
            "fraction_at_least_observed": float(
                np.mean(np.asarray(permutation_aurocs) >= 0.9981531531531531)
            ),
        },
        "learning_curve": learning_curve,
        "interpretation_scope": (
            "Permutation results validate the locked selected-layer analysis, not the "
            "entire layer/C selection procedure."
        ),
    }
    output_path = metrics_dir / f"{suffix}_artifact_checks.json"
    write_json(output_path, summary, artifact_identity(config))

    plot_config = config["plot"]
    plt.rcParams.update({"font.size": plot_config["font_size"]})
    curve_summary = []
    for fraction in fractions:
        values = np.asarray(
            [row["test_auroc"] for row in learning_curve if row["fraction"] == fraction]
        )
        curve_summary.append((fraction, values.mean(), values.min(), values.max()))
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    x = [entry[0] for entry in curve_summary]
    y = [entry[1] for entry in curve_summary]
    lower = [max(0.0, entry[1] - entry[2]) for entry in curve_summary]
    upper = [max(0.0, entry[3] - entry[1]) for entry in curve_summary]
    ax.errorbar(
        x,
        y,
        yerr=[lower, upper],
        marker="o",
        color=plot_config["palette"]["neutral"],
        capsize=3,
    )
    ax.axhline(0.5, color="#777777", linestyle="--", linewidth=1)
    ax.set(xlabel="Fraction of independent training groups", ylabel="Test AUROC")
    ax.set_title("Cities truth probe reaches ceiling with few groups")
    ax.set_ylim(0.45, 1.01)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    figure_path = resolve(root, config["paths"]["figures_dir"]) / f"{suffix}_learning_curve.png"
    fig.savefig(figure_path, dpi=plot_config["dpi"])
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", default="cities")
    parser.add_argument("--position", default="statement_last")
    parser.add_argument("--permutations", type=int, default=20)
    parser.add_argument("--learning-repeats", type=int, default=5)
    args = parser.parse_args()
    run_checks(
        args.config,
        args.dataset,
        args.position,
        args.permutations,
        args.learning_repeats,
    )


if __name__ == "__main__":
    main()
