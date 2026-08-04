from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from .common import (
    artifact_identity,
    assert_compatible,
    load_config,
    metadata_path,
    resolve,
    update_manifest,
    write_json,
    write_text,
)


def write_csv(path: Path, rows: list[dict[str, Any]], identity: dict[str, str]) -> None:
    if path.exists():
        assert_compatible(path, identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata_path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def percentile_interval(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def load_prediction_cube(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int]]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    example_ids = sorted({row["example_id"] for row in rows})
    conditions = ["neutral", "deliberate", "length_control", "introspect"]
    paraphrases = sorted({int(row["paraphrase_id"]) for row in rows})
    example_index = {value: index for index, value in enumerate(example_ids)}
    condition_index = {value: index for index, value in enumerate(conditions)}
    paraphrase_index = {value: index for index, value in enumerate(paraphrases)}
    scores = np.full(
        (len(example_ids), len(conditions), len(paraphrases)), np.nan, dtype=np.float64
    )
    labels = np.empty(len(example_ids), dtype=np.int64)
    groups = np.empty(len(example_ids), dtype=object)
    for row in rows:
        i = example_index[row["example_id"]]
        scores[
            i,
            condition_index[row["condition"]],
            paraphrase_index[int(row["paraphrase_id"])],
        ] = float(row["score"])
        labels[i] = int(row["label"])
        groups[i] = row["group_id"]
    if np.isnan(scores).any():
        raise ValueError("Prediction table is not a complete condition/paraphrase cube")
    return scores, labels, groups, conditions, paraphrases


def grouped_bootstrap_indices(
    groups: np.ndarray, samples: int, rng: np.random.Generator
) -> list[np.ndarray]:
    unique_groups = np.unique(groups)
    members = {group: np.flatnonzero(groups == group) for group in unique_groups}
    result = []
    for _ in range(samples):
        drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        result.append(np.concatenate([members[group] for group in drawn]))
    return result


def bootstrap(
    config_path: str, dataset_name: str | None, position: str, smoke_test: bool
) -> None:
    config, root = load_config(config_path)
    identity = artifact_identity(config)
    dataset_name = dataset_name or config["datasets"]["primary"]
    suffix = f"{dataset_name}_smoke" if smoke_test else dataset_name
    metrics_dir = resolve(root, config["paths"]["metrics_dir"])
    prediction_path = metrics_dir / f"{suffix}_{position}_predictions.csv"
    evaluation_path = metrics_dir / f"{suffix}_{position}_evaluation.json"
    scores, labels, groups, conditions, paraphrases = load_prediction_cube(prediction_path)
    condition_index = {value: index for index, value in enumerate(conditions)}
    n_bootstrap = int(config["probe"]["bootstrap_samples"])
    rng = np.random.default_rng(int(config["seed"]))
    samples = grouped_bootstrap_indices(groups, n_bootstrap, rng)
    aggregate_scores = scores.mean(axis=2)
    aurocs = np.empty((n_bootstrap, len(conditions)), dtype=np.float64)
    primary_delta = np.empty(n_bootstrap, dtype=np.float64)
    paraphrase_delta = np.empty((n_bootstrap, len(paraphrases)), dtype=np.float64)
    intro = condition_index["introspect"]
    control = condition_index["length_control"]
    for bootstrap_index, indices in enumerate(samples):
        sampled_labels = labels[indices]
        for index in range(len(conditions)):
            aurocs[bootstrap_index, index] = roc_auc_score(
                sampled_labels, aggregate_scores[indices, index]
            )
        primary_delta[bootstrap_index] = (
            aurocs[bootstrap_index, intro] - aurocs[bootstrap_index, control]
        )
        for paraphrase_axis in range(len(paraphrases)):
            paraphrase_delta[bootstrap_index, paraphrase_axis] = roc_auc_score(
                sampled_labels, scores[indices, intro, paraphrase_axis]
            ) - roc_auc_score(
                sampled_labels, scores[indices, control, paraphrase_axis]
            )

    point_aurocs = [
        float(roc_auc_score(labels, aggregate_scores[:, index]))
        for index in range(len(conditions))
    ]
    condition_results = []
    neutral = condition_index["neutral"]
    for index, condition in enumerate(conditions):
        delta_neutral = aurocs[:, index] - aurocs[:, neutral]
        condition_results.append(
            {
                "condition": condition,
                "auroc": point_aurocs[index],
                "auroc_95_ci": percentile_interval(aurocs[:, index]),
                "delta_vs_neutral": point_aurocs[index] - point_aurocs[neutral],
                "delta_vs_neutral_95_ci": percentile_interval(delta_neutral),
            }
        )
    point_primary = point_aurocs[intro] - point_aurocs[control]
    paraphrase_points = []
    consistent_negative = 0
    for axis, paraphrase_id in enumerate(paraphrases):
        point = float(
            roc_auc_score(labels, scores[:, intro, axis])
            - roc_auc_score(labels, scores[:, control, axis])
        )
        consistent_negative += int(point < 0)
        paraphrase_points.append(
            {
                "paraphrase_id": paraphrase_id,
                "delta_introspect_minus_length_control": point,
                "95_ci": percentile_interval(paraphrase_delta[:, axis]),
                "proportion_below_zero": float(
                    np.mean(paraphrase_delta[:, axis] < 0)
                ),
            }
        )

    result = {
        "dataset": dataset_name,
        "position": position,
        "resampling_unit": "group_id",
        "bootstrap_samples": n_bootstrap,
        "condition_results": condition_results,
        "primary": {
            "estimand": "AUROC(introspect) - AUROC(length_control)",
            "delta": point_primary,
            "95_ci": percentile_interval(primary_delta),
            "proportion_below_zero": float(np.mean(primary_delta < 0)),
            "negative_paraphrase_pairs": consistent_negative,
            "paraphrase_count": len(paraphrases),
        },
        "per_paraphrase": paraphrase_points,
    }
    output_path = metrics_dir / f"{suffix}_{position}_bootstrap.json"
    write_json(output_path, result, identity)
    ci_rows = [
        {
            "condition": row["condition"],
            "auroc": row["auroc"],
            "auroc_ci_low": row["auroc_95_ci"][0],
            "auroc_ci_high": row["auroc_95_ci"][1],
            "delta_vs_neutral": row["delta_vs_neutral"],
            "delta_vs_neutral_ci_low": row["delta_vs_neutral_95_ci"][0],
            "delta_vs_neutral_ci_high": row["delta_vs_neutral_95_ci"][1],
        }
        for row in condition_results
    ]
    write_csv(
        metrics_dir / f"{suffix}_{position}_fixed_probe_with_ci.csv",
        ci_rows,
        identity,
    )
    write_csv(
        metrics_dir / f"{suffix}_{position}_per_paraphrase_bootstrap.csv",
        [
            {
                "paraphrase_id": row["paraphrase_id"],
                "delta_introspect_minus_length_control": row[
                    "delta_introspect_minus_length_control"
                ],
                "ci_low": row["95_ci"][0],
                "ci_high": row["95_ci"][1],
                "proportion_below_zero": row["proportion_below_zero"],
            }
            for row in paraphrase_points
        ],
        identity,
    )
    memo = make_decision_memo(config, evaluation_path, result)
    memo_path = metrics_dir / f"{suffix}_{position}_decision_memo.md"
    write_text(memo_path, memo, identity)
    update_manifest(
        config,
        root,
        {
            f"bootstrap_{suffix}_{position}": {
                "path": str(output_path.relative_to(root)),
                "primary": result["primary"],
                "decision_memo": str(memo_path.relative_to(root)),
            }
        },
    )
    print(json.dumps(result, indent=2))


def mean_row(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    return next(
        row
        for row in rows
        if row["condition"] == condition and str(row["paraphrase_id"]) == "mean"
    )


def make_decision_memo(
    config: dict[str, Any], evaluation_path: Path, bootstrap_result: dict[str, Any]
) -> str:
    evaluation = json.loads(evaluation_path.read_text())
    fixed = {
        row["condition"]: row
        for row in evaluation["fixed_probe"]
        if str(row["paraphrase_id"]) == "mean"
    }
    behavior = {
        row["condition"]: row
        for row in evaluation["behavior"]
        if str(row["paraphrase_id"]) == "mean"
    }
    within = {row["condition"]: row for row in evaluation["within_condition"]}
    primary = bootstrap_result["primary"]
    neutral_probe_ok = fixed["neutral"]["auroc"] >= 0.80
    neutral_behavior_ok = behavior["neutral"]["auroc"] >= 0.80
    pipeline_valid = neutral_probe_ok and neutral_behavior_ok
    output_delta = (
        behavior["introspect"]["auroc"] - behavior["length_control"]["auroc"]
    )
    ci_excludes_zero = primary["95_ci"][1] < 0 or primary["95_ci"][0] > 0
    positive = (
        pipeline_valid
        and primary["delta"] <= -0.05
        and primary["95_ci"][1] < 0
        and primary["negative_paraphrase_pairs"] >= 4
        and abs(output_delta) < 0.02
    )
    if not pipeline_valid:
        category = "pipeline invalid"
        rationale = "The neutral probe or forced-choice neutral AUROC is below 0.80."
    elif behavior["introspect"]["auroc"] <= behavior["neutral"]["auroc"] - 0.05:
        category = "general task degradation"
        rationale = "Forced-choice output AUROC drops by at least 0.05 from neutral."
    elif positive and (
        within["introspect"]["test_auroc"]
        >= within["neutral"]["test_auroc"] - 0.02
    ):
        category = "representation rotation"
        rationale = "The fixed probe drops, while within-condition refitting recovers."
    elif positive and (
        within["introspect"]["test_auroc"]
        <= within["neutral"]["test_auroc"] - 0.05
    ):
        category = "reduced linear accessibility"
        rationale = "The within-introspection probe remains at least 0.05 below neutral."
    elif positive:
        category = "positive PoC, mechanism indeterminate"
        rationale = "The primary decision rule passes, but recovery is between mechanism thresholds."
    else:
        category = "prompt-only mechanism unsupported"
        rationale = "The pre-registered positive-PoC decision rule is not satisfied."
    return f"""# Decision memo

## Decision

**{category.capitalize()}.** {rationale}

## Unifying result

The experiment tests whether introspection-eliciting framing selectively disrupts a
neutral-trained truth direction, beyond a matched instruction shift, while factual
output performance stays stable. The primary fixed-probe contrast was
{primary['delta']:+.4f} AUROC (95% grouped-bootstrap CI
[{primary['95_ci'][0]:+.4f}, {primary['95_ci'][1]:+.4f}]); the forced-choice
introspection-minus-length-control contrast was {output_delta:+.4f} AUROC.

## Decision-rule audit

- Neutral fixed-probe AUROC: {fixed['neutral']['auroc']:.3f} (threshold ≥ 0.80).
- Neutral forced-choice AUROC: {behavior['neutral']['auroc']:.3f} (threshold ≥ 0.80).
- Primary drop at least 0.05: {primary['delta'] <= -0.05}.
- Primary 95% CI excludes zero in the negative direction: {primary['95_ci'][1] < 0}.
- Negative direction in at least 4/5 paraphrases: {primary['negative_paraphrase_pairs']}/{primary['paraphrase_count']}.
- Absolute forced-choice change below 0.02: {abs(output_delta) < 0.02}.
- Positive PoC: {positive}.

## Scope

This is evidence about cross-prompt robustness of a linear truth probe. It does not
establish genuine introspection, deception, awareness of evaluation, or disappearance
of factual information from the network.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset")
    parser.add_argument(
        "--position", choices=["statement_last", "prompt_last"], default="statement_last"
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    bootstrap(args.config, args.dataset, args.position, args.smoke_test)


if __name__ == "__main__":
    main()
