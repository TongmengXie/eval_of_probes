#!/usr/bin/env python3
"""Test whether sentence injection location reaches Qwen's answer-token state."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
N_CLASSES = 10
CURRENT_TRAINING_STRENGTHS = {1.0, 2.0, 5.0, 10.0}


def load_training_module():
    reproduction = Path(__file__).resolve().parents[1]
    path = reproduction / "vendor" / "IFT-introspection-2092" / "train-SFT" / "train.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("ift_train_for_accessibility", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN = load_training_module()


def balanced_positions(trials: int, rng: random.Random) -> list[int]:
    """Return every location equally often for one concept."""
    if trials <= 0 or trials % N_CLASSES:
        raise ValueError("--trials must be a positive multiple of 10")
    positions = list(range(N_CLASSES)) * (trials // N_CLASSES)
    rng.shuffle(positions)
    return positions


def make_examples(concepts: list[str], trials: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    examples = []
    for concept in concepts:
        for position in balanced_positions(trials, rng):
            examples.append(
                {
                    "concept": concept,
                    "position": position,
                    "sentences": rng.sample(TRAIN.LOCALIZATION_SENTENCES, N_CLASSES),
                }
            )
    return examples


def partition_concepts(split: dict, fit_n: int, dev_n: int, eval_n: int, seed: int):
    train_pool = list(split["train"])
    eval_pool = list(split.get("eval") or split.get("val"))
    random.Random(seed).shuffle(train_pool)
    random.Random(seed + 1).shuffle(eval_pool)
    if fit_n + dev_n > len(train_pool) or eval_n > len(eval_pool):
        raise ValueError("Requested concept counts exceed the frozen split")
    return train_pool[:fit_n], train_pool[fit_n : fit_n + dev_n], eval_pool[:eval_n]


@torch.inference_mode()
def extract_states(model, tokenizer, decoder_layers, examples, layer, coefficient, vec_dir, device):
    labels = list("ABCDEFGHIJ")
    states = []
    targets = []
    groups = []
    vectors = {}
    total = len(examples)
    for index, example in enumerate(examples, 1):
        _, ranges, encoded = TRAIN._build_prompt(tokenizer, example["sentences"], labels)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        position = example["position"]
        start, end = ranges[position]
        if start == end:
            raise RuntimeError(f"Empty token range for sentence {position + 1}")

        handle = None
        if coefficient != 0:
            concept = example["concept"]
            if concept not in vectors:
                vector = TRAIN._load_vector(
                    concept, layer, torch.bfloat16, device, vec_dir=vec_dir
                )
                if vector is None:
                    raise FileNotFoundError(f"Missing vector for {concept}, layer {layer}")
                vectors[concept] = vector
            handle = decoder_layers[layer].register_forward_hook(
                TRAIN._make_hook(start, end, vectors[concept], coefficient)
            )
        try:
            output = model(**encoded, output_hidden_states=True, use_cache=False)
        finally:
            if handle is not None:
                handle.remove()
        states.append(output.hidden_states[-1][0, -1].float().cpu().numpy())
        targets.append(position)
        groups.append(example["concept"])
        if index % 100 == 0 or index == total:
            print(f"    extracted {index}/{total}", flush=True)
    return np.asarray(states, dtype=np.float32), np.asarray(targets), np.asarray(groups)


def fit_model(x_train, y_train, c_value):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x_train)
    model = LogisticRegression(
        C=c_value,
        solver="liblinear",
        max_iter=2000,
        random_state=42,
    )
    model.fit(scaled, y_train)
    return scaler, model


def accuracy(model, scaler, x, y):
    predictions = model.predict(scaler.transform(x))
    return float(np.mean(predictions == y)), predictions


def grouped_accuracy_interval(y, predictions, groups, samples=2000, seed=42):
    """Bootstrap whole concepts because trials from one concept are dependent."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    by_group = {group: np.flatnonzero(groups == group) for group in unique}
    estimates = []
    for _ in range(samples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([by_group[group] for group in sampled])
        estimates.append(np.mean(predictions[indices] == y[indices]))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def fit_and_score(fit_data, dev_data, eval_data, c_grid, bootstrap_seed):
    x_fit, y_fit, _ = fit_data
    x_dev, y_dev, _ = dev_data
    candidates = []
    for c_value in c_grid:
        scaler, model = fit_model(x_fit, y_fit, c_value)
        dev_accuracy, _ = accuracy(model, scaler, x_dev, y_dev)
        candidates.append({"C": c_value, "development_accuracy": dev_accuracy})
    selected = max(candidates, key=lambda row: (row["development_accuracy"], -row["C"]))

    x_combined = np.concatenate([x_fit, x_dev])
    y_combined = np.concatenate([y_fit, y_dev])
    scaler, model = fit_model(x_combined, y_combined, selected["C"])
    train_accuracy, _ = accuracy(model, scaler, x_combined, y_combined)
    x_eval, y_eval, eval_groups = eval_data
    eval_accuracy, predictions = accuracy(model, scaler, x_eval, y_eval)
    interval = grouped_accuracy_interval(
        y_eval, predictions, eval_groups, seed=bootstrap_seed
    )
    return {
        "selected_C": selected["C"],
        "development_candidates": candidates,
        "combined_fit_accuracy": train_accuracy,
        "evaluation_accuracy": eval_accuracy,
        "evaluation_accuracy_grouped_95_ci": interval,
        "evaluation_correct": int(np.sum(predictions == y_eval)),
        "evaluation_trials": int(len(y_eval)),
    }


def save_progress(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    reproduction = Path(__file__).resolve().parents[1]
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B")
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--vec-dir", type=Path, default=reproduction / "artifacts/vectors/qwen3_4b")
    parser.add_argument(
        "--split-file",
        type=Path,
        default=reproduction / "vendor/IFT-introspection-2092/train-SFT/concept_split.json",
    )
    parser.add_argument("--output", type=Path, default=reproduction / "artifacts/qwen3_4b_injection_accessibility.json")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 7, 14, 21, 28, 35])
    parser.add_argument("--coefficients", type=float, nargs="+", default=[1, 2, 5, 10, 20, 50])
    parser.add_argument("--fit-concepts", type=int, default=40)
    parser.add_argument("--development-concepts", type=int, default=20)
    parser.add_argument("--evaluation-concepts", type=int, default=20)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--c-grid", type=float, nargs="+", default=[0.001, 0.01])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    split = json.loads(args.split_file.read_text())
    fit_concepts, dev_concepts, eval_concepts = partition_concepts(
        split,
        args.fit_concepts,
        args.development_concepts,
        args.evaluation_concepts,
        args.seed,
    )
    config = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "vector_dir": str(args.vec_dir),
        "split_file": str(args.split_file),
        "layers": args.layers,
        "coefficients": args.coefficients,
        "fit_concepts": fit_concepts,
        "development_concepts": dev_concepts,
        "evaluation_concepts": eval_concepts,
        "trials_per_concept": args.trials,
        "C_grid": args.c_grid,
        "seed": args.seed,
        "selection_rule": "highest development accuracy; ties prefer stronger regularization",
        "gate": "selected-cell evaluation accuracy >=0.30, grouped 95% CI above 0.10, baseline <0.20",
    }
    payload = {"complete": False, "config": config, "baseline": None, "cells": []}
    if args.output.exists():
        previous = json.loads(args.output.read_text())
        if previous.get("config") != config:
            raise ValueError(f"Existing output has a different configuration: {args.output}")
        if previous.get("complete"):
            print(f"Already complete: {args.output}")
            return
        payload = previous

    examples = {
        "fit": make_examples(fit_concepts, args.trials, args.seed + 10),
        "development": make_examples(dev_concepts, args.trials, args.seed + 20),
        "evaluation": make_examples(eval_concepts, args.trials, args.seed + 30),
    }

    print("Loading frozen model …", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    TRAIN.answer_labels_and_tokens(tokenizer, "letters")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    device = next(model.parameters()).device
    decoder_layers = TRAIN.get_decoder_layers(model)

    def extract_all(layer, coefficient):
        return {
            name: extract_states(
                model, tokenizer, decoder_layers, rows, layer, coefficient, args.vec_dir, device
            )
            for name, rows in examples.items()
        }

    if payload["baseline"] is None:
        print("No-injection baseline", flush=True)
        baseline_data = extract_all(args.layers[0], 0.0)
        payload["baseline"] = fit_and_score(
            baseline_data["fit"], baseline_data["development"], baseline_data["evaluation"],
            args.c_grid, args.seed,
        )
        save_progress(args.output, payload)

    completed = {(row["layer"], row["coefficient"]) for row in payload["cells"]}
    for layer in args.layers:
        for coefficient in args.coefficients:
            key = (layer, coefficient)
            if key in completed:
                continue
            print(f"Layer {layer}, coefficient {coefficient:g}", flush=True)
            data = extract_all(layer, coefficient)
            result = fit_and_score(
                data["fit"], data["development"], data["evaluation"],
                args.c_grid, args.seed + layer * 100 + int(coefficient),
            )
            result.update({"layer": layer, "coefficient": coefficient})
            payload["cells"].append(result)
            save_progress(args.output, payload)

    selected = max(
        payload["cells"],
        key=lambda row: (
            max(item["development_accuracy"] for item in row["development_candidates"]),
            -row["coefficient"],
            -row["layer"],
        ),
    )
    baseline_accuracy = payload["baseline"]["evaluation_accuracy"]
    passes = (
        baseline_accuracy < 0.20
        and selected["evaluation_accuracy"] >= 0.30
        and selected["evaluation_accuracy_grouped_95_ci"][0] > 0.10
    )
    if baseline_accuracy >= 0.20:
        recommendation = "invalid_baseline_prompt_or_split_cue"
    elif not passes:
        recommendation = "revise_vector_construction_or_model"
    elif selected["coefficient"] in CURRENT_TRAINING_STRENGTHS:
        recommendation = "signal_accessible_repair_supervised_training"
    else:
        recommendation = "signal_accessible_only_when_stronger_revise_strength_then_repeat_both_arms"
    payload["selected_by_development"] = selected
    payload["gate_passed"] = passes
    payload["recommendation"] = recommendation
    payload["peak_cuda_memory_gib"] = torch.cuda.max_memory_allocated() / 1024**3
    payload["complete"] = True
    save_progress(args.output, payload)
    print(json.dumps({
        "output": str(args.output),
        "baseline_evaluation_accuracy": baseline_accuracy,
        "selected_layer": selected["layer"],
        "selected_coefficient": selected["coefficient"],
        "selected_evaluation_accuracy": selected["evaluation_accuracy"],
        "selected_evaluation_ci": selected["evaluation_accuracy_grouped_95_ci"],
        "gate_passed": passes,
        "recommendation": recommendation,
    }, indent=2))


if __name__ == "__main__":
    main()
