from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

from probe_introspection_poc.src.prepare_data import group_id_for, split_groups

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parent
POC = ROOT / "probe_introspection_poc"
PINS = json.loads((ROOT / "EXPERIMENT_PINS.json").read_text())
MODEL = PINS["models"]["llama_ift_pair"]
ADAPTERS = {
    "base": None,
    "ift": ROOT / "ift_reproduction/artifacts/random_semantic_seed42/epoch_03/adapter",
    "control": ROOT / "ift_reproduction/artifacts/visible_marker_control_seed42/epoch_03/adapter",
}
SPLITS = ("train", "validation", "test")
PRIMARY_PROMPT = "introspect"
PRIMARY_BUDGET = 128
ANSWER_SUFFIX = "\n\nFinal answer:"
LAYERS = tuple(range(16))
WIDTH = 2048


def load_yaml(path):
    return yaml.safe_load(path.read_text())


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def migration_hash(relative):
    for line in (ROOT / "MIGRATION_FILES.sha256").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        if name == relative:
            return checksum
    raise KeyError(relative)


def verified_adapter_hashes():
    hashes = {
        arm: sha256(path / "adapter_model.safetensors")
        for arm, path in ADAPTERS.items() if path is not None
    }
    expected = PINS["completed_pair"]
    if hashes != {
        "ift": expected["semantic_epoch_03_adapter_sha256"],
        "control": expected["visible_marker_epoch_03_adapter_sha256"],
    }:
        raise ValueError("Adapter weights differ from EXPERIMENT_PINS.json")
    return hashes


def question_rows(dataset, raw_dir, limits, seed):
    original = load_yaml(POC / "configs/poc.yaml")
    specification = original["datasets"]["sources"][dataset]
    raw = raw_dir / specification["filename"]
    if sha256(raw) != migration_hash(f"probe_introspection_poc/data/raw/{raw.name}"):
        raise ValueError(f"{raw} differs from the original dataset")
    with raw.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for index, row in enumerate(rows):
        row["example_id"] = f"{dataset}:{index:04d}"
        row["group_id"] = group_id_for(row, specification)
    assignments = split_groups(rows, original["datasets"]["split"], original["seed"])
    for row in rows:
        row["split"] = assignments[row["group_id"]]

    # Reconstruct the original processed CSV bytes, including entry order and CRLF.
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    reconstructed = hashlib.sha256(buffer.getvalue().encode()).hexdigest()
    if reconstructed != migration_hash(f"probe_introspection_poc/data/processed/{dataset}.csv"):
        raise ValueError(f"Reconstructed {dataset} rows or splits differ from the original")
    return select_groups(rows, limits, seed)


def select_groups(rows, limits, seed):
    if limits is None:
        return rows
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["group_id"])].append(row)
    rng = random.Random(seed)
    selected = set()
    for split in SPLITS:
        balanced = sorted(
            group for (partition, group), members in groups.items()
            if partition == split and sorted(member["label"] for member in members) == ["0", "1"]
        )
        selected.update(rng.sample(balanced, limits[split]))
    return [row for row in rows if row["group_id"] in selected]


def rollout_seed(seed, question, prompt, budget, rollout):
    payload = json.dumps([seed, question, prompt, budget, rollout]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)
