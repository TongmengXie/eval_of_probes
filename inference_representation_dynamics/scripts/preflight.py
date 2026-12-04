from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .common import (
    ADAPTERS, LAYERS, MODEL, STUDY, WIDTH, load_yaml, question_rows, verified_adapter_hashes,
)


def resource_estimate(stage, questions):
    factor = len(ADAPTERS) * len(stage["prompts"]) * stage["rollouts"]
    return {
        "rows": factor * questions * len(stage["budgets"]),
        "maximum_generated_tokens": factor * questions * sum(stage["budgets"]),
        "activation_bytes": factor * questions * len(stage["budgets"]) * len(LAYERS) * WIDTH * 2,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=STUDY / "artifacts/inputs/raw")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    print("Verified adapter hashes", verified_adapter_hashes())
    config = load_yaml(STUDY / "configs/study.yaml")
    for name, stage in config["stages"].items():
        questions = sum(
            len(question_rows(dataset, args.raw_dir, stage["groups_per_split"], config["seed"]))
            for dataset in stage["datasets"]
        )
        print(name, resource_estimate(stage, questions))
    print("Filesystem free bytes", shutil.disk_usage(STUDY).free, flush=True)
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    print("CUDA available", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("CUDA device", torch.cuda.get_device_name(), "free/total bytes", torch.cuda.mem_get_info())
    try:
        snapshot = Path(snapshot_download(
            MODEL["model_id"], revision=MODEL["revision"], cache_dir=args.cache_dir,
            local_files_only=True,
        ))
    except LocalEntryNotFoundError:
        raise SystemExit(f"Pinned Llama snapshot missing from cache: {MODEL['revision']}") from None
    if not (snapshot / "config.json").is_file() or not list(snapshot.glob("model*.safetensors")):
        raise SystemExit(f"Pinned Llama snapshot is incomplete: {snapshot}")
    print(snapshot)


if __name__ == "__main__":
    main()
