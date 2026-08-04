from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .common import (
    artifact_identity,
    assert_compatible,
    load_config,
    metadata_path,
    resolve,
    sha256_file,
    update_manifest,
    write_json,
)


def group_id_for(row: dict[str, str], dataset_config: dict[str, Any]) -> str:
    if "group_columns" in dataset_config:
        values = [row[column].strip() for column in dataset_config["group_columns"]]
    elif "unordered_group_columns" in dataset_config:
        values = sorted(row[column].strip() for column in dataset_config["unordered_group_columns"])
    else:
        raise ValueError("Dataset needs group_columns or unordered_group_columns")
    payload = "\x1f".join(values)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def split_groups(
    rows: list[dict[str, str]], ratios: dict[str, float], seed: int
) -> dict[str, str]:
    names = ["train", "validation", "test"]
    if abs(sum(ratios[name] for name in names) - 1.0) > 1e-8:
        raise ValueError("Split ratios must sum to one")
    by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)
    # Stratify by the label signature of each group. Both target datasets have
    # one true and one false statement per group.
    strata: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for group_id, group_rows in by_group.items():
        signature = tuple(sorted(int(row["label"]) for row in group_rows))
        strata[signature].append(group_id)
    assignment: dict[str, str] = {}
    rng = random.Random(seed)
    for group_ids in strata.values():
        group_ids = sorted(group_ids)
        rng.shuffle(group_ids)
        n = len(group_ids)
        n_train = round(n * ratios["train"])
        n_validation = round(n * ratios["validation"])
        boundaries = [n_train, n_train + n_validation]
        for index, group_id in enumerate(group_ids):
            split = names[0] if index < boundaries[0] else names[1] if index < boundaries[1] else names[2]
            assignment[group_id] = split
    return assignment


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(destination)


def data_audit(rows: list[dict[str, str]]) -> dict[str, Any]:
    split_labels: dict[str, Counter[int]] = defaultdict(Counter)
    for row in rows:
        split_labels[row["split"]][int(row["label"])] += 1
    examples = {
        str(label): [row["statement"] for row in rows if int(row["label"]) == label][:5]
        for label in (0, 1)
    }
    return {
        "row_count": len(rows),
        "class_counts": dict(Counter(int(row["label"]) for row in rows)),
        "duplicate_statements": len(rows) - len({row["statement"] for row in rows}),
        "group_count": len({row["group_id"] for row in rows}),
        "split_class_counts": {
            split: dict(counts) for split, counts in sorted(split_labels.items())
        },
        "examples": examples,
    }


def write_csv(path: Path, rows: list[dict[str, str]], identity: dict[str, str]) -> None:
    if path.exists() and assert_compatible(path, identity):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    metadata_path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def prepare(config_path: str) -> None:
    config, root = load_config(config_path)
    identity = artifact_identity(config)
    raw_dir = resolve(root, config["paths"]["raw_dir"])
    processed_dir = resolve(root, config["paths"]["processed_dir"])
    all_splits: dict[str, dict[str, str]] = {}
    audits: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    audit_table: list[dict[str, Any]] = []

    for dataset_name, dataset_config in config["datasets"]["sources"].items():
        raw_path = raw_dir / dataset_config["filename"]
        if not raw_path.exists():
            download(dataset_config["url"], raw_path)
        hashes[dataset_name] = sha256_file(raw_path)
        with raw_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        required = {"statement", "label"}
        if not rows or not required.issubset(rows[0]):
            raise ValueError(f"{raw_path} lacks required columns {sorted(required)}")
        for index, row in enumerate(rows):
            row["example_id"] = f"{dataset_name}:{index:04d}"
            row["group_id"] = group_id_for(row, dataset_config)
            if int(row["label"]) not in (0, 1):
                raise ValueError(f"Invalid binary label in row {index}")
        assignments = split_groups(rows, config["datasets"]["split"], int(config["seed"]))
        for row in rows:
            row["split"] = assignments[row["group_id"]]
        write_csv(processed_dir / f"{dataset_name}.csv", rows, identity)
        all_splits[dataset_name] = assignments
        audits[dataset_name] = data_audit(rows)
        for split in ("all", "train", "validation", "test"):
            selected_rows = rows if split == "all" else [row for row in rows if row["split"] == split]
            counts = Counter(int(row["label"]) for row in selected_rows)
            audit_table.append(
                {
                    "dataset": dataset_name,
                    "split": split,
                    "rows": len(selected_rows),
                    "class_0": counts[0],
                    "class_1": counts[1],
                    "positive_fraction": counts[1] / len(selected_rows),
                    "groups": len({row["group_id"] for row in selected_rows}),
                    "duplicate_statements": len(selected_rows)
                    - len({row["statement"] for row in selected_rows}),
                }
            )

    split_path = resolve(root, config["paths"]["splits"])
    write_json(split_path, all_splits, identity)
    audit_path = resolve(root, config["paths"]["metrics_dir"]) / "data_audit.json"
    write_json(audit_path, audits, identity)
    audit_csv = resolve(root, config["paths"]["metrics_dir"]) / "data_audit.csv"
    write_csv(audit_csv, audit_table, identity)
    update_manifest(config, root, {"dataset_hashes": hashes, "data_audit": audits})
    print(json.dumps(audits, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    prepare(args.config)


if __name__ == "__main__":
    main()
