from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .common import ADAPTERS, PRIMARY_BUDGET, PRIMARY_PROMPT, sha256, write_csv, write_json
from .probes import evaluate_dataset

AUROC = ("refit_linear", "fixed_linear", "refit_at_fixed_layer", "nonlinear")
COLORS = {"base": "#667784", "ift": "#2662a5", "control": "#c2592c"}
LABELS = {"base": "Base", "ift": "Semantic IFT", "control": "Visible-marker control"}
PANEL_METRICS = ("refit_linear", "fixed_linear", "correct")


def cluster_weights(groups, draws, seed):
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=draws,
    )
    return counts[:, inverse]


def bootstrap_auc(values, labels, weights):
    order = np.argsort(values, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1]
    sorted_weights = weights[:, order]
    pos = np.add.reduceat(sorted_weights * labels[order], starts, axis=1)
    neg = np.add.reduceat(sorted_weights * (1 - labels[order]), starts, axis=1)
    numerator = (pos * (neg.cumsum(axis=1) - 0.5 * neg)).sum(axis=1)
    denominator = pos.sum(axis=1) * neg.sum(axis=1)
    return np.divide(
        numerator, denominator, where=denominator != 0,
        out=np.full(len(weights), np.nan),
    )


def interval(draws):
    return dict(zip(("ci_low", "ci_high"), map(float, np.nanquantile(draws, (0.025, 0.975)))))


def summarize(dataset, labels, groups, predictions, draws, seed):
    weights = cluster_weights(groups, draws, seed)
    metrics = {}
    samples = {}
    for (arm, prompt, budget), measures in predictions.items():
        for metric, rollouts in measures.items():
            values = rollouts.mean(axis=1)
            if metric in AUROC:
                estimate = float(roc_auc_score(labels, values))
                bootstrap = bootstrap_auc(values, labels, weights)
            else:
                estimate = float(values.mean())
                bootstrap = (weights @ values) / weights.sum(axis=1)
            key = (arm, prompt, budget, metric)
            samples[key] = bootstrap
            metrics[key] = {
                "dataset": dataset, "model": arm, "prompt": prompt, "budget": budget,
                "metric": metric, "estimate": estimate, **interval(bootstrap),
                "mean_within_question_sd": (
                    float(rollouts.std(axis=1, ddof=1).mean()) if rollouts.shape[1] > 1 else None
                ),
                "valid_bootstrap_draws": int(np.isfinite(bootstrap).sum()),
            }

    def contrast(name, metric, prompt, budget, terms):
        effect = sum(sign * metrics[key]["estimate"] for key, sign in terms)
        bootstrap = sum(sign * samples[key] for key, sign in terms)
        return {
            "dataset": dataset, "prompt": prompt, "budget": budget, "metric": metric,
            "effect": name, "estimate": effect, **interval(bootstrap),
            "valid_bootstrap_draws": int(np.isfinite(bootstrap).sum()),
            "primary": dataset == "cities" and prompt == PRIMARY_PROMPT
            and budget == PRIMARY_BUDGET and metric == "refit_linear" and name == "interaction_vs_zero",
        }

    effects = []
    for arm, prompt, budget, metric in metrics:
        if arm != "ift":
            continue
        terms = [(("ift", prompt, budget, metric), 1), (("control", prompt, budget, metric), -1)]
        effects.append(contrast("ift_minus_control", metric, prompt, budget, terms))
        if budget:
            interaction = terms + [(("ift", prompt, 0, metric), -1), (("control", prompt, 0, metric), 1)]
            effects.append(contrast("interaction_vs_zero", metric, prompt, budget, interaction))
            if prompt != "neutral":
                comparator = "education" if prompt == "interpretability" else "neutral"
                reference = [
                    ((model, comparator, token_limit, measure), -sign)
                    for (model, _, token_limit, measure), sign in interaction
                ]
                effects.append(contrast(f"interaction_vs_{comparator}", metric, prompt, budget, interaction + reference))
    return list(metrics.values()), effects


def plot(rows, dataset, prompts, output, stage):
    import matplotlib.pyplot as plt

    titles = ("A  Refitted linear probe AUROC", "B  Fixed linear probe AUROC", "C  Forced-choice accuracy")
    figure, axes = plt.subplots(len(prompts), 3, figsize=(11, 3.35 * len(prompts) + 0.7),
                               squeeze=False, sharex=True, layout="constrained")
    for row_axes, prompt in zip(axes, prompts, strict=True):
        for axis, title, metric in zip(row_axes, titles, PANEL_METRICS, strict=True):
            for arm in ADAPTERS:
                series = sorted(
                    (row for row in rows if row["dataset"] == dataset and row["prompt"] == prompt
                     and row["metric"] == metric and row["model"] == arm),
                    key=lambda row: row["budget"],
                )
                x = [row["budget"] for row in series]
                axis.plot(x, [row["estimate"] for row in series], marker="o",
                          color=COLORS[arm], label=LABELS[arm])
                axis.fill_between(x, [row["ci_low"] for row in series],
                                  [row["ci_high"] for row in series], alpha=0.15, color=COLORS[arm])
            axis.set_xticks(x)
            axis.set_ylim(0, 1.02)
            axis.grid(axis="y", alpha=0.2)
            axis.set_title(title, fontsize=11, loc="left")
        row_axes[0].set_ylabel(prompt.replace("_", " ").capitalize())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    figure.supxlabel("Requested reasoning budget (tokens)")
    if stage == "pilot":
        figure.supylabel("Pilot estimates", fontsize=10)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def run(extraction, output):
    analysis_started = time.monotonic()
    completion = json.loads((extraction / "complete.json").read_text())
    manifest_path = extraction / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    stage = manifest["stage"]
    config = manifest["study"]
    stages = config["stages"][stage]
    expected_cells = len(stages["datasets"]) * len(ADAPTERS) * len(stages["prompts"]) * len(stages["budgets"])
    if completion["cells_completed"] != expected_cells:
        raise ValueError("Extraction did not complete the configured matrix")
    output.mkdir(parents=True)
    all_metrics, all_effects = [], []
    for dataset in stages["datasets"]:
        questions, labels, test, predictions, layerwise, audit = evaluate_dataset(extraction / dataset, manifest, output)
        groups = np.asarray([row["group_id"] for row in questions])[test]
        metrics, effects = summarize(
            dataset, labels[test], groups, predictions, config["probes"]["bootstrap_draws"], config["seed"],
        )
        all_metrics.extend(metrics)
        all_effects.extend(effects)
        write_csv(output / f"{dataset}_layerwise.csv", layerwise)
        with (output / f"{dataset}_validation.csv").open("x", newline="") as handle:
            columns = list(dict.fromkeys(key for entry in audit for key in entry))
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(audit)
    write_csv(output / "metrics.csv", all_metrics)
    write_csv(output / "effects.csv", all_effects)
    write_csv(output / "primary_effect_table.csv", [
        row for row in all_effects
        if row["dataset"] == "cities" and row["prompt"] == PRIMARY_PROMPT
        and row["metric"] in PANEL_METRICS and row["effect"] == "interaction_vs_zero"
    ])
    baseline = [
        row for row in all_metrics if row["prompt"] == "neutral" and row["budget"] == 0
        and row["metric"] in ("correct", "answer_valid", "refit_linear")
    ]
    limits = config["gates"]
    thresholds = {
        "correct": limits["minimum_neutral_accuracy"],
        "answer_valid": limits["minimum_answer_validity"],
        "refit_linear": limits["minimum_neutral_probe_auroc"],
    }
    checks = [
        {**row, "threshold": thresholds[row["metric"]], "passed": row["estimate"] >= thresholds[row["metric"]]}
        for row in baseline
    ]
    checks.extend(
        {**row, "threshold": limits["minimum_answer_validity"],
         "passed": row["estimate"] >= limits["minimum_answer_validity"]}
        for row in all_metrics if row["metric"] == "answer_valid"
        and (row["prompt"], row["budget"]) != ("neutral", 0)
    )
    passed = stage != "pilot" or all(row["passed"] for row in checks)
    if stage != "smoke":
        plot(all_metrics, "cities", [PRIMARY_PROMPT], output / "primary.png", stage)
        for dataset in stages["datasets"]:
            prompts = [prompt for prompt in stages["prompts"] if dataset != "cities" or prompt != PRIMARY_PROMPT]
            if prompts:
                plot(all_metrics, dataset, prompts, output / f"{dataset}_supplement.png", stage)
    if stage == "pilot":
        resources = completion["cell_resources"]
        baseline_seconds = sum(row["elapsed_seconds"] for row in resources if row["budget"] == 0)
        baseline_rows = sum(row["rows"] for row in resources if row["budget"] == 0)
        seconds_per_row = baseline_seconds / baseline_rows
        tokens = completion["actual_generated_tokens"]
        cell_seconds = sum(row["elapsed_seconds"] for row in resources)
        total_rows = sum(row["rows"] for row in resources)
        extra_seconds = max(0.0, cell_seconds - seconds_per_row * total_rows)
        from .preflight import resource_estimate
        main_estimate = resource_estimate(config["stages"]["main"], 1496 + 1980)
        upper = seconds_per_row * main_estimate["rows"] + (
            extra_seconds / tokens * main_estimate["maximum_generated_tokens"] if tokens else 0
        )
        write_json(output / "resource_projection.json", {
            "pilot_zero_budget_seconds_per_row": seconds_per_row,
            "pilot_additional_seconds_per_generated_token": extra_seconds / tokens if tokens else None,
            "main_estimate": main_estimate,
            "main_projected_generation_and_extraction_hours_at_token_caps": upper / 3600 if tokens else None,
            "analysis_elapsed_seconds": time.monotonic() - analysis_started,
        })
    write_json(output / "gate.json", {
        "stage": stage, "passed": passed, "identity": manifest["identity"],
        "extraction_manifest_sha256": sha256(manifest_path), "baseline_checks": checks,
        "extraction_resources": completion,
    })
    if not passed:
        raise SystemExit(f"{stage} baseline quality gates did not pass")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.extraction, args.output)


if __name__ == "__main__":
    main()
