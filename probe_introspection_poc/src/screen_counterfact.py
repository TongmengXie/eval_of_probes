from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .analysis_utils import fit_logistic
from .artifact_checks import _fit_sparse_logistic
from .common import (
    artifact_identity,
    assert_compatible,
    load_config,
    metadata_path,
    require_disk_space,
    resolve,
    write_json,
)
from .extract_activations import (
    create_or_open,
    load_model_and_tokenizer,
    teacher_forced_log_probability,
    unique_answer_ids,
)
from .render_prompts import build_user_prompt, find_statement_last_token


SCREEN_VERSION = "counterfact-neutral-v1"


def _screen_version(task_name: str) -> str:
    return f"{task_name}-neutral-v1"


def _identity(
    config: dict[str, Any], groups: int, task_name: str = "counterfact"
) -> dict[str, str]:
    return {
        **artifact_identity(config),
        "screen_version": _screen_version(task_name),
        "screen_groups": str(groups),
    }


def _group_id(relation: str, subject: str) -> str:
    return hashlib.sha256(f"{relation}\0{subject}".encode()).hexdigest()[:16]


def _allocate_quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    # Three groups per relation permits one relation-matched group in every split.
    eligible = {key: value for key, value in counts.items() if value >= 3}
    minimum = 3 * len(eligible)
    if minimum > total:
        raise ValueError(f"{total} groups cannot cover {len(eligible)} relations three ways")
    remaining = total - minimum
    weight_total = sum(eligible.values())
    raw = {key: remaining * value / weight_total for key, value in eligible.items()}
    quotas = {
        key: min(value, 3 + int(np.floor(raw[key]))) for key, value in eligible.items()
    }
    unassigned = total - sum(quotas.values())
    order = sorted(
        eligible,
        key=lambda key: (raw[key] - np.floor(raw[key]), eligible[key], key),
        reverse=True,
    )
    while unassigned:
        progressed = False
        for key in order:
            if quotas[key] < eligible[key]:
                quotas[key] += 1
                unassigned -= 1
                progressed = True
                if not unassigned:
                    break
        if not progressed:
            raise ValueError("Not enough eligible groups to meet requested sample size")
    return quotas


def _load_source_rows(
    source_path: Path, task_name: str, seed: int
) -> list[dict[str, str]]:
    if task_name == "counterfact":
        with source_path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    if task_name != "openbookqa":
        raise ValueError(f"Unsupported screening task: {task_name}")
    rng = random.Random(seed + 40_003)
    rows: list[dict[str, str]] = []
    with source_path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            choices = {choice["label"]: choice["text"] for choice in item["question"]["choices"]}
            correct = choices[item["answerKey"]]
            distractors = [text for label, text in choices.items() if label != item["answerKey"]]
            distractor = rng.choice(distractors)
            stem = item["question"]["stem"].strip()
            for target, label in ((correct, "1"), (distractor, "0")):
                rows.append(
                    {
                        "statement": f'The answer to the question "{stem}" is "{target}".',
                        "label": label,
                        "relation": "OpenBookQA question-answer correctness",
                        "subject": str(item["id"]),
                        "target": target,
                        "true_target": correct,
                    }
                )
    return rows


def prepare(
    config_path: str,
    source: str,
    groups: int,
    task_name: str = "counterfact",
) -> Path:
    config, root = load_config(config_path)
    identity = _identity(config, groups, task_name)
    source_path = Path(source).resolve()
    source_rows = _load_source_rows(source_path, task_name, int(config["seed"]))
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in source_rows:
        grouped.setdefault((row["relation"], row["subject"]), []).append(row)
    paired = {
        key: rows
        for key, rows in grouped.items()
        if len(rows) == 2 and {int(row["label"]) for row in rows} == {0, 1}
    }
    by_relation: dict[str, list[tuple[str, str]]] = {}
    for relation, subject in paired:
        by_relation.setdefault(relation, []).append((relation, subject))
    quotas = _allocate_quotas(
        {relation: len(keys) for relation, keys in by_relation.items()}, groups
    )
    rng = random.Random(int(config["seed"]) + 30_003)
    selected: list[tuple[tuple[str, str], str]] = []
    split_counts = {"train": 0, "validation": 0, "test": 0}
    for relation in sorted(quotas):
        keys = sorted(by_relation[relation])
        rng.shuffle(keys)
        keys = keys[: quotas[relation]]
        n_validation = max(1, int(round(0.2 * len(keys))))
        n_test = max(1, int(round(0.2 * len(keys))))
        if n_validation + n_test >= len(keys):
            n_validation = n_test = 1
        n_train = len(keys) - n_validation - n_test
        assignments = (
            ["train"] * n_train
            + ["validation"] * n_validation
            + ["test"] * n_test
        )
        rng.shuffle(assignments)
        for key, split in zip(keys, assignments, strict=True):
            selected.append((key, split))
            split_counts[split] += 1

    rows: list[dict[str, Any]] = []
    for key, split in selected:
        group_id = _group_id(*key)
        for source_row in paired[key]:
            rows.append(
                {
                    "example_id": f"{task_name}:{len(rows):04d}",
                    "group_id": group_id,
                    "split": split,
                    "statement": source_row["statement"],
                    "label": int(source_row["label"]),
                    "relation": source_row["relation"],
                    "subject": source_row["subject"],
                    "target": source_row["target"],
                }
            )
    rows.sort(key=lambda row: row["example_id"])
    output_dir = root / "data" / "screening" / task_name
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_path = output_dir / f"sample_{groups}.csv"
    if processed_path.exists():
        assert_compatible(processed_path, identity)
    temporary = processed_path.with_name(processed_path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(processed_path)
    metadata_path(processed_path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")

    tokenizer = __import__("src.render_prompts", fromlist=["load_tokenizer"]).load_tokenizer(
        config
    )
    prompts = yaml.safe_load((root / "prompts" / "conditions.yaml").read_text())
    instruction = prompts["neutral"][0]
    rendered_path = output_dir / f"sample_{groups}_rendered.jsonl"
    records: list[dict[str, Any]] = []
    for row in rows:
        user_prompt = build_user_prompt(instruction, row["statement"])
        rendered = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": config["system_prompt"]},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=bool(config["model"].get("add_generation_prompt", True)),
            date_string=str(config["model"]["template_date"]),
        )
        input_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if len(input_ids) > int(config["model"]["max_length"]):
            raise ValueError(f"Screen prompt has {len(input_ids)} tokens: {row['example_id']}")
        records.append(
            {
                **row,
                "rendered_prompt": rendered,
                "input_ids": input_ids,
                "statement_last_index": find_statement_last_token(
                    tokenizer, rendered, row["statement"], input_ids
                ),
            }
        )
    rng.shuffle(records)
    if rendered_path.exists():
        assert_compatible(rendered_path, identity)
    temporary = rendered_path.with_name(rendered_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(rendered_path)
    metadata_path(rendered_path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    summary = {
        "task": task_name,
        "requested_groups": groups,
        "selected_groups": len(selected),
        "examples": len(rows),
        "relations": len(quotas),
        "group_split_counts": split_counts,
        "label_counts": {
            str(label): sum(int(row["label"]) == label for row in rows) for label in (0, 1)
        },
        "source_rows": len(source_rows),
        "eligible_paired_groups": len(paired),
        "maximum_prompt_tokens": max(len(record["input_ids"]) for record in records),
    }
    write_json(output_dir / f"sample_{groups}_summary.json", summary, identity)
    print(json.dumps(summary, indent=2))
    return rendered_path


def extract(
    config_path: str, groups: int, task_name: str = "counterfact"
) -> Path:
    config, root = load_config(config_path)
    identity = _identity(config, groups, task_name)
    output_dir = root / "data" / "screening" / task_name
    rendered_path = output_dir / f"sample_{groups}_rendered.jsonl"
    with rendered_path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    model, tokenizer, device = load_model_and_tokenizer(config)
    example_ids = sorted(record["example_id"] for record in records)
    example_index = {value: index for index, value in enumerate(example_ids)}
    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    shape = (len(example_ids), n_layers, hidden_size)
    base = resolve(root, config["paths"]["activation_dir"]) / f"{task_name}_screen_{groups}"
    activation_path = base / "statement_last.npy"
    behavior_path = base / "behavior_score.npy"
    complete_path = base / "complete.npy"
    additional = 0
    if not activation_path.exists():
        additional += int(np.prod(shape)) * np.dtype(np.float16).itemsize
    if not behavior_path.exists():
        additional += len(example_ids) * np.dtype(np.float32).itemsize
    if not complete_path.exists():
        additional += len(example_ids) * np.dtype(np.bool_).itemsize
    require_disk_space(
        activation_path,
        int(additional * 1.05),
        float(config["extraction"]["minimum_free_gb_after_write"]),
    )
    print(
        f"Preflight: {additional / 1024**2:.1f} MiB additional allocation; "
        f"shape={shape}; device={device}"
    )
    activations = create_or_open(activation_path, shape, np.float16, identity, np.nan)
    behavior = create_or_open(
        behavior_path, (len(example_ids),), np.float32, identity, np.nan
    )
    complete = create_or_open(
        complete_path, (len(example_ids),), np.bool_, identity, False
    )
    answer_true = unique_answer_ids(tokenizer, config["model"]["answer_variants"]["true"])
    answer_false = unique_answer_ids(tokenizer, config["model"]["answer_variants"]["false"])
    pending = [record for record in records if not complete[example_index[record["example_id"]]]]
    batch_size = int(config["model"]["batch_size"])
    import torch

    for batch_start in range(0, len(pending), batch_size):
        batch = pending[batch_start : batch_start + batch_size]
        base_ids = [record["input_ids"] for record in batch]
        maximum = max(map(len, base_ids))
        input_ids = torch.full(
            (len(batch), maximum), tokenizer.pad_token_id, dtype=torch.long, device=device
        )
        attention = torch.zeros_like(input_ids)
        for row_index, ids in enumerate(base_ids):
            input_ids[row_index, : len(ids)] = torch.tensor(ids, device=device)
            attention[row_index, : len(ids)] = 1
        with torch.inference_mode():
            output = model(
                input_ids=input_ids,
                attention_mask=attention,
                output_hidden_states=True,
                use_cache=False,
            )
            stacked = torch.stack(output.hidden_states[1:], dim=1)
            true_logp = teacher_forced_log_probability(
                model, base_ids, answer_true, tokenizer.pad_token_id, device
            )
            false_logp = teacher_forced_log_probability(
                model, base_ids, answer_false, tokenizer.pad_token_id, device
            )
        for row_index, record in enumerate(batch):
            index = example_index[record["example_id"]]
            token_index = int(record["statement_last_index"])
            activations[index] = (
                stacked[row_index, :, token_index, :].float().cpu().numpy().astype(np.float16)
            )
            behavior[index] = true_logp[row_index] - false_logp[row_index]
            complete[index] = True
        activations.flush()
        behavior.flush()
        complete.flush()
        batch_number = batch_start // batch_size + 1
        if batch_number == 1 or batch_number % 100 == 0 or bool(complete.all()):
            print(f"Extracted {int(complete.sum())}/{len(complete)} examples")
    write_json(
        base / "metadata.json",
        {
            **identity,
            "complete": bool(complete.all()),
            "shape": list(shape),
            "axes": {"example_id": example_ids, "layer": list(range(n_layers))},
            "device": device,
            "behavior_score": "logsumexp P(True variants) - logsumexp P(False variants)",
        },
        identity,
    )
    return base


def analyze(
    config_path: str, groups: int, task_name: str = "counterfact"
) -> dict[str, Any]:
    config, root = load_config(config_path)
    identity = _identity(config, groups, task_name)
    sample_path = root / "data" / "screening" / task_name / f"sample_{groups}.csv"
    with sample_path.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    rows_by_id = {row["example_id"]: row for row in source_rows}
    base = resolve(root, config["paths"]["activation_dir"]) / f"{task_name}_screen_{groups}"
    metadata = json.loads((base / "metadata.json").read_text())
    rows = [rows_by_id[example_id] for example_id in metadata["axes"]["example_id"]]
    activations = np.load(base / "statement_last.npy", mmap_mode="r")
    behavior = np.load(base / "behavior_score.npy")
    labels = np.asarray([int(row["label"]) for row in rows])
    splits = np.asarray([row["split"] for row in rows])
    train = splits == "train"
    validation = splits == "validation"
    test = splits == "test"
    c_grid = [float(value) for value in config["probe"]["c_grid"]]
    max_iter = int(config["probe"]["max_iter"])
    candidates: list[dict[str, Any]] = []
    fitted: list[tuple[Any, Any, float, float]] = []
    for layer in range(activations.shape[1]):
        x_train = np.asarray(activations[train, layer, :], dtype=np.float32)
        best: tuple[float, float, Any, Any] | None = None
        for c_value in c_grid:
            scaler, model = fit_logistic(x_train, labels[train], c_value, max_iter)
            score = model.decision_function(
                scaler.transform(np.asarray(activations[validation, layer, :], dtype=np.float32))
            )
            auroc = float(roc_auc_score(labels[validation], score))
            candidates.append({"layer": layer, "C": c_value, "validation_auroc": auroc})
            candidate = (auroc, -c_value, scaler, model)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        assert best is not None
        fitted.append((best[2], best[3], -best[1], best[0]))
    selected_layer = int(np.argmax([item[3] for item in fitted]))
    scaler, probe, selected_c, validation_auroc = fitted[selected_layer]
    probe_score = probe.decision_function(
        scaler.transform(np.asarray(activations[test, selected_layer, :], dtype=np.float32))
    )
    probe_test = float(roc_auc_score(labels[test], probe_score))
    behavior_test = float(roc_auc_score(labels[test], behavior[test]))

    statements = np.asarray([row["statement"] for row in rows])
    text_vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=30_000
    )
    x_text_train = text_vectorizer.fit_transform(statements[train])
    text_model, text_c, text_validation = _fit_sparse_logistic(
        x_text_train,
        labels[train],
        text_vectorizer.transform(statements[validation]),
        labels[validation],
        c_grid,
        max_iter,
    )
    text_test = float(
        roc_auc_score(
            labels[test], text_model.decision_function(text_vectorizer.transform(statements[test]))
        )
    )
    records = [
        {"relation": row["relation"], "surface_target": row["target"]} for row in rows
    ]
    metadata_vectorizer = DictVectorizer(sparse=True)
    x_meta_train = metadata_vectorizer.fit_transform(
        [records[index] for index in np.flatnonzero(train)]
    )
    x_meta_validation = metadata_vectorizer.transform(
        [records[index] for index in np.flatnonzero(validation)]
    )
    x_meta_test = metadata_vectorizer.transform(
        [records[index] for index in np.flatnonzero(test)]
    )
    meta_model, meta_c, meta_validation = _fit_sparse_logistic(
        x_meta_train,
        labels[train],
        x_meta_validation,
        labels[validation],
        c_grid,
        max_iter,
    )
    meta_test = float(
        roc_auc_score(labels[test], meta_model.decision_function(x_meta_test))
    )
    balance = float(labels.mean())
    criteria = {
        "probe_auroc_at_least_0.80": probe_test >= 0.80,
        "probe_auroc_below_0.95": probe_test < 0.95,
        "behavior_auroc_at_least_0.80": behavior_test >= 0.80,
        "lexical_baseline_at_most_0.65": text_test <= 0.65,
        "metadata_baseline_at_most_0.65": meta_test <= 0.65,
        "at_least_500_groups": groups >= 500,
        "balanced_labels": abs(balance - 0.5) < 1e-12,
    }
    summary = {
        "task": task_name,
        "screen_version": _screen_version(task_name),
        "groups": groups,
        "examples": len(rows),
        "selected_layer": selected_layer,
        "selected_C": selected_c,
        "validation_probe_auroc": validation_auroc,
        "test_probe_auroc": probe_test,
        "test_behavior_auroc": behavior_test,
        "test_lexical_baseline_auroc": text_test,
        "test_metadata_baseline_auroc": meta_test,
        "lexical_selected_C": text_c,
        "lexical_validation_auroc": text_validation,
        "metadata_selected_C": meta_c,
        "metadata_validation_auroc": meta_validation,
        "label_prevalence": balance,
        "criteria": criteria,
        "selected_for_full_experiment": all(criteria.values()),
        "layer_C_validation_results": candidates,
    }
    metrics_dir = resolve(root, config["paths"]["metrics_dir"])
    write_json(metrics_dir / f"{task_name}_screen_{groups}.json", summary, identity)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--source", default="data/raw/counterfact_true_false.csv"
    )
    parser.add_argument(
        "--task-name",
        choices=["counterfact", "openbookqa"],
        default="counterfact",
    )
    parser.add_argument("--groups", type=int, default=600)
    parser.add_argument("--stage", choices=["prepare", "extract", "analyze", "all"], default="all")
    args = parser.parse_args()
    if args.stage in {"prepare", "all"}:
        prepare(args.config, args.source, args.groups, args.task_name)
    if args.stage in {"extract", "all"}:
        extract(args.config, args.groups, args.task_name)
    if args.stage in {"analyze", "all"}:
        analyze(args.config, args.groups, args.task_name)


if __name__ == "__main__":
    main()
