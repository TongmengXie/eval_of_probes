from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    artifact_identity,
    assert_compatible,
    condition_order,
    load_config,
    metadata_path,
    require_disk_space,
    resolve,
    update_manifest,
    write_json,
)


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def select_records(
    records: list[dict[str, Any]], smoke_test: bool, smoke_examples: int, smoke_paraphrases: int
) -> list[dict[str, Any]]:
    if not smoke_test:
        return records
    example_ids = sorted({record["example_id"] for record in records})[:smoke_examples]
    keep = set(example_ids)
    return [
        record
        for record in records
        if record["example_id"] in keep and record["paraphrase_id"] < smoke_paraphrases
    ]


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return requested


def resolve_dtype(name: str, device: str) -> Any:
    import torch

    if device == "cpu":
        return torch.float32
    choices = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in choices:
        raise ValueError(f"Unsupported model dtype: {name}")
    return choices[name]


def load_model_and_tokenizer(config: dict[str, Any]) -> tuple[Any, Any, str]:
    if bool(config["model"].get("local_files_only", False)):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_config = config["model"]
    device = resolve_device(str(model_config.get("device", "auto")))
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["name"],
        revision=model_config.get("tokenizer_revision", model_config["revision"]),
        local_files_only=bool(model_config.get("local_files_only", False)),
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_config["name"],
        revision=model_config["revision"],
        local_files_only=bool(model_config.get("local_files_only", False)),
        torch_dtype=resolve_dtype(str(model_config["dtype"]), device),
    )
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.set_grad_enabled(False)
    return model, tokenizer, device


def unique_answer_ids(tokenizer: Any, variants: list[str]) -> list[list[int]]:
    unique: list[list[int]] = []
    for variant in variants:
        ids = tokenizer.encode(variant, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Answer variant tokenized to nothing: {variant!r}")
        if ids not in unique:
            unique.append(ids)
    return unique


def teacher_forced_log_probability(
    model: Any,
    base_ids: list[list[int]],
    answer_options: list[list[int]],
    pad_token_id: int,
    device: str,
) -> np.ndarray:
    import torch

    sequences: list[list[int]] = []
    descriptors: list[tuple[int, int, int]] = []
    for example_index, prompt_ids in enumerate(base_ids):
        for option_ids in answer_options:
            sequences.append(prompt_ids + option_ids)
            descriptors.append((example_index, len(prompt_ids), len(option_ids)))
    maximum = max(map(len, sequences))
    input_ids = torch.full(
        (len(sequences), maximum), pad_token_id, dtype=torch.long, device=device
    )
    attention = torch.zeros_like(input_ids)
    for index, sequence in enumerate(sequences):
        input_ids[index, : len(sequence)] = torch.tensor(sequence, device=device)
        attention[index, : len(sequence)] = 1
    logits = model(input_ids=input_ids, attention_mask=attention).logits
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    by_example: list[list[Any]] = [[] for _ in base_ids]
    for row_index, (example_index, prompt_length, answer_length) in enumerate(descriptors):
        option = sequences[row_index][prompt_length:]
        total = torch.zeros((), device=device)
        for token_offset, token_id in enumerate(option):
            prediction_index = prompt_length + token_offset - 1
            total = total + log_probs[row_index, prediction_index, token_id]
        by_example[example_index].append(total)
    return np.asarray(
        [torch.logsumexp(torch.stack(values), dim=0).cpu().item() for values in by_example],
        dtype=np.float32,
    )


def storage_bytes(shape: tuple[int, ...], positions: int) -> int:
    return int(np.prod(shape)) * np.dtype(np.float16).itemsize * positions


def extraction_paths(base: Path) -> dict[str, Path]:
    return {
        "statement_last": base / "statement_last.npy",
        "prompt_last": base / "prompt_last.npy",
        "behavior": base / "behavior_score.npy",
        "complete": base / "complete.npy",
        "metadata": base / "metadata.json",
    }


def create_or_open(
    path: Path,
    shape: tuple[int, ...],
    dtype: Any,
    identity: dict[str, str],
    fill: float | bool,
) -> np.memmap:
    if path.exists():
        assert_compatible(path, identity)
        array = np.lib.format.open_memmap(path, mode="r+")
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise RuntimeError(
                f"Existing array {path} has shape/dtype {array.shape}/{array.dtype}; "
                f"expected {shape}/{np.dtype(dtype)}"
            )
        return array
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    array[...] = fill
    array.flush()
    metadata_path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    return array


def extract(config_path: str, dataset_name: str | None, smoke_test: bool) -> None:
    config, root = load_config(config_path)
    identity = artifact_identity(config)
    dataset_name = dataset_name or config["datasets"]["primary"]
    if dataset_name not in config["datasets"]["sources"]:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    rendered_path = resolve(root, config["paths"]["rendered_dir"]) / f"{dataset_name}.jsonl"
    records = select_records(
        load_records(rendered_path),
        smoke_test,
        int(config["extraction"]["smoke_examples"]),
        int(config["extraction"]["smoke_paraphrases"]),
    )
    if not records:
        raise RuntimeError("No rendered records selected")
    model, tokenizer, device = load_model_and_tokenizer(config)
    conditions = ["neutral", "deliberate", "length_control", "introspect"]
    example_ids = sorted({record["example_id"] for record in records})
    paraphrase_ids = sorted({int(record["paraphrase_id"]) for record in records})
    example_index = {value: index for index, value in enumerate(example_ids)}
    condition_index = {value: index for index, value in enumerate(conditions)}
    paraphrase_index = {value: index for index, value in enumerate(paraphrase_ids)}
    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    shape = (
        len(example_ids),
        len(conditions),
        len(paraphrase_ids),
        n_layers,
        hidden_size,
    )
    suffix = f"{dataset_name}_smoke" if smoke_test else dataset_name
    base = resolve(root, config["paths"]["activation_dir"]) / suffix
    paths = extraction_paths(base)
    estimated = storage_bytes(shape, len(config["extraction"]["positions"]))
    one_position_bytes = storage_bytes(shape, 1)
    score_shape = (len(example_ids), len(conditions), len(paraphrase_ids))
    additional_bytes = sum(
        one_position_bytes
        for position in config["extraction"]["positions"]
        if not paths[position].exists()
    )
    if not paths["behavior"].exists():
        additional_bytes += int(np.prod(score_shape)) * np.dtype(np.float32).itemsize
    if not paths["complete"].exists():
        additional_bytes += int(np.prod(score_shape)) * np.dtype(np.bool_).itemsize
    require_disk_space(
        paths["statement_last"],
        int(additional_bytes * 1.05),
        float(config["extraction"]["minimum_free_gb_after_write"]),
    )
    print(
        f"Preflight: {estimated / 1024**3:.2f} GiB total activations, "
        f"{additional_bytes / 1024**3:.2f} GiB additional allocation; "
        f"shape={shape}; device={device}"
    )
    position_arrays = {
        position: create_or_open(
            paths[position], shape, np.float16, identity, np.nan
        )
        for position in config["extraction"]["positions"]
    }
    behavior = create_or_open(
        paths["behavior"], score_shape, np.float32, identity, np.nan
    )
    complete = create_or_open(
        paths["complete"], score_shape, np.bool_, identity, False
    )
    answer_true = unique_answer_ids(tokenizer, config["model"]["answer_variants"]["true"])
    answer_false = unique_answer_ids(tokenizer, config["model"]["answer_variants"]["false"])

    pending = [
        record
        for record in records
        if not complete[
            example_index[record["example_id"]],
            condition_index[record["condition"]],
            paraphrase_index[int(record["paraphrase_id"])],
        ]
    ]
    batch_size = int(config["model"]["batch_size"])
    import torch

    for batch_start in range(0, len(pending), batch_size):
        batch = pending[batch_start : batch_start + batch_size]
        base_ids = [record["input_ids"] for record in batch]
        maximum = max(map(len, base_ids))
        input_ids = torch.full(
            (len(batch), maximum),
            tokenizer.pad_token_id,
            dtype=torch.long,
            device=device,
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
            hidden_states = output.hidden_states[1:]
            if len(hidden_states) != n_layers:
                raise RuntimeError(
                    f"Expected {n_layers} layer outputs, found {len(hidden_states)}"
                )
            stacked = torch.stack(hidden_states, dim=1)
            true_logp = teacher_forced_log_probability(
                model, base_ids, answer_true, tokenizer.pad_token_id, device
            )
            false_logp = teacher_forced_log_probability(
                model, base_ids, answer_false, tokenizer.pad_token_id, device
            )
        for row_index, record in enumerate(batch):
            indices = (
                example_index[record["example_id"]],
                condition_index[record["condition"]],
                paraphrase_index[int(record["paraphrase_id"])],
            )
            for position in config["extraction"]["positions"]:
                token_index = int(record[f"{position}_index"])
                if token_index >= len(record["input_ids"]):
                    raise IndexError(f"Invalid {position} index for {record['example_id']}")
                vector = stacked[row_index, :, token_index, :].float().cpu().numpy()
                position_arrays[position][indices] = vector.astype(np.float16)
            behavior[indices] = true_logp[row_index] - false_logp[row_index]
            complete[indices] = True
        for array in [*position_arrays.values(), behavior, complete]:
            array.flush()
        batch_number = batch_start // batch_size + 1
        done = int(complete.sum())
        if batch_number == 1 or batch_number % 100 == 0 or done == complete.size:
            print(f"Extracted {done}/{complete.size} condition-paraphrase records")

    metadata = {
        **identity,
        "dataset": dataset_name,
        "smoke_test": smoke_test,
        "shape": list(shape),
        "axes": {
            "example_id": example_ids,
            "condition": conditions,
            "paraphrase_id": paraphrase_ids,
            "layer": list(range(n_layers)),
            "hidden_dim": hidden_size,
        },
        "positions": list(position_arrays),
        "storage_dtype": "float16",
        "behavior_score": "logsumexp P(True variants) - logsumexp P(False variants)",
        "answer_token_ids": {"true": answer_true, "false": answer_false},
        "complete": bool(complete.all()),
        "estimated_activation_bytes": estimated,
        "device": device,
    }
    write_json(paths["metadata"], metadata, identity)
    update_manifest(
        config,
        root,
        {
            f"extraction_{suffix}": {
                "path": str(base.relative_to(root)),
                "shape": list(shape),
                "complete": bool(complete.all()),
                "device": device,
            }
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    extract(args.config, args.dataset, args.smoke_test)


if __name__ == "__main__":
    main()
