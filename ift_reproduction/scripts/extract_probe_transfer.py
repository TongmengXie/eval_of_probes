#!/usr/bin/env python3
"""Extract matched truth-task activations across pre-IFT and LoRA checkpoints."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


CHECKPOINTS = ("pre", "epoch_01", "epoch_02", "epoch_03")
MODEL_REVISION = "9213176726f574b556790deb65791e0c5aa438b6"
RESERVE_BYTES = 4 * 1024**3


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(project: Path, task: str, groups: int):
    data_dir = project / "data" / "screening" / task
    rows_path = data_dir / f"sample_{groups}.csv"
    rendered_path = data_dir / f"sample_{groups}_rendered.jsonl"
    with rows_path.open(newline="", encoding="utf-8") as handle:
        source = {row["example_id"]: row for row in csv.DictReader(handle)}
    with rendered_path.open(encoding="utf-8") as handle:
        rendered = [json.loads(line) for line in handle if line.strip()]
    rendered.sort(key=lambda row: row["example_id"])
    if set(source) != {row["example_id"] for row in rendered}:
        raise ValueError(f"Rendered/source ID mismatch for {task}")
    return rendered, [source[row["example_id"]] for row in rendered], rendered_path


def create_or_open(path: Path, shape, dtype, fill_value):
    if path.exists():
        array = np.lib.format.open_memmap(path, mode="r+")
        if array.shape != tuple(shape) or array.dtype != np.dtype(dtype):
            raise ValueError(
                f"Existing {path} is {array.shape}/{array.dtype}; expected {shape}/{np.dtype(dtype)}"
            )
        return array
    array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    array[...] = fill_value
    array.flush()
    return array


def load_model(base_model: str, adapters_root: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for checkpoint extraction")
    free_bytes, _ = torch.cuda.mem_get_info()
    minimum_free = 8 * 1024**3
    if free_bytes < minimum_free:
        raise RuntimeError(
            f"GPU headroom preflight failed: {free_bytes / 1024**3:.2f} GiB free; "
            "wait until at least 8 GiB is free so the model is not CPU-offloaded"
        )
    is_local = Path(base_model).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        revision=None if is_local else MODEL_REVISION,
        local_files_only=is_local,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        revision=None if is_local else MODEL_REVISION,
        local_files_only=is_local,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model = PeftModel.from_pretrained(
        base,
        adapters_root / "epoch_01" / "adapter",
        adapter_name="epoch_01",
        is_trainable=False,
    )
    for name in ("epoch_02", "epoch_03"):
        model.load_adapter(adapters_root / name / "adapter", adapter_name=name, is_trainable=False)
    return model.eval(), tokenizer


def adapter_context(model, checkpoint: str):
    if checkpoint == "pre":
        return model.disable_adapter()
    model.set_adapter(checkpoint)
    return contextlib.nullcontext()


def extract_task(
    task: str,
    groups: int,
    project: Path,
    base_model: str,
    adapters_root: Path,
    output_root: Path,
    batch_size: int,
    limit: int | None,
):
    records, rows, rendered_path = load_records(project, task, groups)
    if limit is not None:
        records, rows = records[:limit], rows[:limit]
    n_examples = len(records)
    n_layers, hidden_size = 16, 2048
    shape = (len(CHECKPOINTS), n_examples, n_layers, hidden_size)
    output_dir = output_root / task
    output_dir.mkdir(parents=True, exist_ok=True)
    activation_path = output_dir / "statement_last.npy"
    complete_path = output_dir / "complete.npy"
    additional = 0
    if not activation_path.exists():
        additional += int(np.prod(shape)) * np.dtype(np.float16).itemsize
    if not complete_path.exists():
        additional += len(CHECKPOINTS) * n_examples * np.dtype(np.bool_).itemsize
    free = shutil.disk_usage(output_dir).free
    if free - additional < RESERVE_BYTES:
        raise OSError(
            f"Storage preflight failed: {free / 1024**3:.2f} GiB free, "
            f"{additional / 1024**3:.2f} GiB requested, 4 GiB reserve"
        )
    print(
        f"{task}: shape={shape}; allocation={additional / 1024**2:.1f} MiB; "
        f"free-before={free / 1024**3:.2f} GiB",
        flush=True,
    )
    activations = create_or_open(activation_path, shape, np.float16, np.nan)
    complete = create_or_open(
        complete_path, (len(CHECKPOINTS), n_examples), np.bool_, False
    )
    model, tokenizer = load_model(base_model, adapters_root)
    device = next(model.parameters()).device
    if int(model.config.num_hidden_layers) != n_layers or int(model.config.hidden_size) != hidden_size:
        raise ValueError("Unexpected base-model architecture")

    for checkpoint_index, checkpoint in enumerate(CHECKPOINTS):
        pending = np.flatnonzero(~complete[checkpoint_index]).tolist()
        if not pending:
            print(f"{task}/{checkpoint}: already complete", flush=True)
            continue
        print(f"{task}/{checkpoint}: {len(pending)} examples pending", flush=True)
        with adapter_context(model, checkpoint):
            for start in range(0, len(pending), batch_size):
                indices = pending[start : start + batch_size]
                sequences = [records[index]["input_ids"] for index in indices]
                maximum = max(map(len, sequences))
                input_ids = torch.full(
                    (len(indices), maximum),
                    tokenizer.pad_token_id,
                    dtype=torch.long,
                    device=device,
                )
                attention_mask = torch.zeros_like(input_ids)
                for row_index, token_ids in enumerate(sequences):
                    length = len(token_ids)
                    input_ids[row_index, :length] = torch.tensor(token_ids, device=device)
                    attention_mask[row_index, :length] = 1
                with torch.inference_mode():
                    output = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    layer_states = output.hidden_states[1:]
                for row_index, example_index in enumerate(indices):
                    token_index = int(records[example_index]["statement_last_index"])
                    activations[checkpoint_index, example_index] = (
                        torch.stack(
                            [state[row_index, token_index] for state in layer_states], dim=0
                        )
                        .float()
                        .cpu()
                        .numpy()
                        .astype(np.float16)
                    )
                    complete[checkpoint_index, example_index] = True
                if start == 0 or (start // batch_size + 1) % 25 == 0:
                    print(
                        f"  {checkpoint}: {int(complete[checkpoint_index].sum())}/{n_examples}",
                        flush=True,
                    )
                activations.flush()
                complete.flush()
        print(f"{task}/{checkpoint}: complete", flush=True)

    adapter_hashes = {
        name: file_sha256(adapters_root / name / "adapter" / "adapter_model.safetensors")
        for name in CHECKPOINTS[1:]
    }
    metadata = {
        "task": task,
        "groups": groups,
        "complete": bool(complete.all()),
        "shape": list(shape),
        "dtype": "float16",
        "axes": {
            "checkpoint": list(CHECKPOINTS),
            "example_id": [record["example_id"] for record in records],
            "layer": list(range(n_layers)),
        },
        "labels": [int(row["label"]) for row in rows],
        "splits": [row["split"] for row in rows],
        "group_ids": [row["group_id"] for row in rows],
        "model_revision": MODEL_REVISION,
        "adapter_sha256": adapter_hashes,
        "activation_position": "last token of factual statement",
        "hidden_state_indexing": "outputs.hidden_states[1:] (post-block states)",
        "rendered_source": str(rendered_path),
        "batch_size": batch_size,
        "peak_cuda_memory_gib": (
            torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None
        ),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({"task": task, "complete": metadata["complete"], "peak_cuda_memory_gib": metadata["peak_cuda_memory_gib"]}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    workspace = Path(__file__).resolve().parents[2]
    parser.add_argument("--tasks", nargs="+", choices=["counterfact", "openbookqa"], default=["counterfact", "openbookqa"])
    parser.add_argument("--groups", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--base-model",
        default="meta-llama/Llama-3.2-1B-Instruct",
        help="Local snapshot path or Hugging Face model ID; remote loads use the frozen revision",
    )
    parser.add_argument("--output-root", type=Path, default=workspace / "ift_reproduction" / "artifacts" / "probe_transfer")
    parser.add_argument(
        "--adapters-root",
        type=Path,
        default=workspace / "ift_reproduction" / "artifacts" / "random_semantic_seed42",
    )
    args = parser.parse_args()
    project = workspace / "probe_introspection_poc"
    for task in args.tasks:
        extract_task(
            task, args.groups, project, args.base_model, args.adapters_root,
            args.output_root, args.batch_size, args.limit,
        )


if __name__ == "__main__":
    main()
