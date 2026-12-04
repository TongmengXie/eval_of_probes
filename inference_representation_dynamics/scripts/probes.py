from __future__ import annotations

import json
from itertools import product

import numpy as np
from sklearn.metrics import roc_auc_score

from ift_reproduction.scripts.analyze_probe_transfer import fit_mlp_source
from probe_introspection_poc.src.analysis_utils import fit_logistic

from .common import ADAPTERS, LAYERS, POC, WIDTH, load_yaml, rollout_seed


BEHAVIOR_METRICS = (
    "correct", "answer_valid", "correct_answer_log_probability",
    "actual_reasoning_tokens", "actual_generated_tokens", "terminated_early", "reasoning_malformed",
)


def read_cell(directory, arm, prompt, budget, questions, prompt_ids, manifest):
    stage = manifest["study"]["stages"][manifest["stage"]]
    repeats = stage["rollouts"]
    stem = directory / f"{arm}_{prompt}_{budget}"
    activations = np.load(stem / "activations.npy", mmap_mode="r")
    expected = (len(questions), repeats, len(LAYERS), WIDTH)
    if activations.shape != expected or activations.dtype != np.float16:
        raise ValueError(f"{stem} has unexpected activation shape or dtype")
    recorded = {key: np.empty(expected[:2]) for key in BEHAVIOR_METRICS}
    count = 0
    with (stem / "metadata.jsonl").open() as handle:
        for index, line in enumerate(handle):
            i, r = divmod(index, repeats)
            row = questions[i]
            metadata = json.loads(line)
            question = row["example_id"]
            paraphrase = r % len(prompt_ids[question][prompt])
            ids = prompt_ids[question][prompt][paraphrase]
            actual = metadata["actual_reasoning_tokens"]
            generated = metadata["actual_generated_tokens"]
            expected_fields = {
                "activation_row": i, "rollout": r, "question_id": question,
                "group_id": row["group_id"], "split": row["split"], "label": int(row["label"]),
                "model_condition": arm, "prompt_condition": prompt,
                "requested_reasoning_tokens": budget, "paraphrase": paraphrase,
                "rollout_seed": rollout_seed(manifest["study"]["seed"], question, prompt, budget, r),
                "token_position": len(ids) + actual + len(manifest["answer_suffix_token_ids"]) - 1,
                "terminated_early": generated < budget,
            }
            if (
                any(metadata[key] != value for key, value in expected_fields.items())
                or generated != len(metadata["generated_token_ids"])
                or not (0 <= actual <= generated <= budget and generated - actual <= 1)
            ):
                raise ValueError(f"{stem} misaligned at metadata row {index}")
            for key, values in recorded.items():
                values[i, r] = metadata[key]
            count += 1
    if count != len(questions) * repeats or not all(np.isfinite(values).all() for values in recorded.values()):
        raise ValueError(f"{stem} has incomplete or nonfinite metadata")
    return activations, recorded


def split_masks(rows):
    questions = [row["example_id"] for row in rows]
    if len(set(questions)) != len(questions):
        raise ValueError("Duplicate question ID")
    assignments = {}
    for row in rows:
        previous = assignments.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("A question group crosses splits")
    split = np.asarray([row["split"] for row in rows])
    labels = np.asarray([int(row["label"]) for row in rows])
    masks = [split == value for value in ("train", "validation", "test")]
    if not np.all(np.logical_or.reduce(masks)) or any(set(labels[mask]) != {0, 1} for mask in masks):
        raise ValueError("Each split must contain both labels")
    return labels, masks


def features(activation, mask, layer):
    return np.asarray(activation[mask, :, layer], dtype=np.float32)


def prediction(probe, x):
    scaler, model = probe
    return model.decision_function(scaler.transform(x.reshape(-1, x.shape[-1]))).reshape(x.shape[:2])


def fit_linear(activation, labels, masks, grid, max_iter):
    train, validation, _ = masks
    fits = {}
    audit = []
    for layer in range(activation.shape[2]):
        x_train = features(activation, train, layer)
        x_validation = features(activation, validation, layer)
        repeated_labels = np.repeat(labels[train], x_train.shape[1])
        best = None
        for c in sorted(grid):
            probe = fit_logistic(x_train.reshape(-1, x_train.shape[-1]), repeated_labels, c, max_iter)
            auc = float(roc_auc_score(labels[validation], prediction(probe, x_validation).mean(axis=1)))
            audit.append({"layer": layer, "c": c, "validation_auroc": auc})
            if best is None or auc > best[0]:
                best = (auc, c, probe)
        fits[layer] = best
    selected = max(fits, key=lambda layer: (fits[layer][0], -fits[layer][1], -layer))
    return fits, selected, audit


def fit_nonlinear(activation, labels, masks, layer, configuration):
    x = features(activation, slice(None), layer)
    repeats = x.shape[1]
    flat = x.reshape(-1, x.shape[-1])
    train, validation, test = (np.repeat(mask, repeats) for mask in masks)
    _, replicates, metadata, device = fit_mlp_source(
        flat, np.repeat(labels, repeats), train, validation, [flat[test]],
        configuration["mlp_seeds"], width=configuration["mlp_width"],
    )
    scores = np.asarray(replicates[0]).reshape(len(metadata), -1, repeats)
    # Average the raw logits to match the existing IFT probe-transfer protocol.
    return scores.mean(axis=0), scores, metadata, device


def evaluate_dataset(directory, manifest, output):
    questions = json.loads((directory / "questions.json").read_text())
    prompt_ids = json.loads((directory / "prompt_tokens.json").read_text())
    labels, masks = split_masks(questions)
    _, _, test = masks
    stage = manifest["study"]["stages"][manifest["stage"]]
    config = load_yaml(POC / "configs/poc.yaml")["probe"]
    layerwise = []
    validations = []
    predictions = {}
    for arm in ADAPTERS:
        baseline, _ = read_cell(directory, arm, "neutral", 0, questions, prompt_ids, manifest)
        baseline_fits, fixed_layer, baseline_audit = fit_linear(
            baseline, labels, masks, config["c_grid"], config["max_iter"],
        )
        scaler, probe = baseline_fits[fixed_layer][2]
        np.savez(
            output / f"{directory.name}_{arm}_fixed.npz",
            layer=fixed_layer, c=baseline_fits[fixed_layer][1], mean=scaler.mean_,
            scale=scaler.scale_, coefficients=probe.coef_, intercept=probe.intercept_,
        )
        for prompt, budget in product(stage["prompts"], stage["budgets"]):
            activation, recorded = read_cell(directory, arm, prompt, budget, questions, prompt_ids, manifest)
            if (prompt, budget) == ("neutral", 0):
                fits, selected, audit = baseline_fits, fixed_layer, baseline_audit
            else:
                fits, selected, audit = fit_linear(activation, labels, masks, config["c_grid"], config["max_iter"])
            cell = {"model": arm, "prompt": prompt, "budget": budget}
            validations.extend({**cell, **row} for row in audit)
            selected_scores = {}
            for layer in LAYERS:
                x = features(activation, test, layer)
                refit = prediction(fits[layer][2], x)
                fixed = prediction(baseline_fits[layer][2], x)
                layerwise.append({
                    **cell, "layer": layer, "selected_refit_layer": selected,
                    "selected_fixed_layer": fixed_layer, "refit_c": fits[layer][1],
                    "fixed_c": baseline_fits[layer][1],
                    "refit_linear": float(roc_auc_score(labels[test], refit.mean(axis=1))),
                    "fixed_linear": float(roc_auc_score(labels[test], fixed.mean(axis=1))),
                })
                if layer == selected:
                    selected_scores["refit_linear"] = refit
                if layer == fixed_layer:
                    selected_scores.update(fixed_linear=fixed, refit_at_fixed_layer=refit)
            mlp, mlp_replicates, mlp_fits, mlp_device = fit_nonlinear(
                activation, labels, masks, selected, manifest["study"]["probes"],
            )
            selected_scores["nonlinear"] = mlp
            predictions[arm, prompt, budget] = {
                **selected_scores, **{key: values[test] for key, values in recorded.items()},
            }
            np.savez(
                output / f"{directory.name}_{arm}_{prompt}_{budget}_predictions.npz",
                **predictions[arm, prompt, budget], nonlinear_replicates=mlp_replicates,
                question_id=np.asarray([row["example_id"] for row in questions])[test],
                group=np.asarray([row["group_id"] for row in questions])[test], label=labels[test],
            )
            validations.extend({
                **cell, "layer": selected, "c": "", "validation_auroc": fit["validation_auroc"],
                "mlp_seed": fit["seed"], "mlp_epoch": fit["best_epoch"], "mlp_device": mlp_device,
            } for fit in mlp_fits)
            print(f"{directory.name} {arm} {prompt} {budget}: probes fitted", flush=True)
    return questions, labels, test, predictions, layerwise, validations
