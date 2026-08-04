from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Any

import yaml

from .common import (
    artifact_identity,
    assert_compatible,
    condition_order,
    load_config,
    metadata_path,
    resolve,
    update_manifest,
)


def find_statement_last_token(
    tokenizer: Any, rendered: str, statement: str, input_ids: list[int]
) -> int:
    start = rendered.rfind(statement)
    if start < 0:
        raise ValueError("Rendered prompt does not contain the statement verbatim")
    end = start + len(statement)
    try:
        encoded = tokenizer(
            rendered,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded["offset_mapping"]
        ids_without_special = encoded["input_ids"]
        if ids_without_special == input_ids:
            indices = [
                i
                for i, (token_start, token_end) in enumerate(offsets)
                if token_end > start and token_start < end
            ]
            if indices:
                return indices[-1]
    except (TypeError, NotImplementedError, ValueError):
        pass

    # Slow-tokenizer fallback. Include common left boundaries because BPE/SentencePiece
    # tokenization can change the first token at a word boundary.
    for prefix in ("", " ", "\n", "\n\nStatement: "):
        candidate = tokenizer.encode(prefix + statement, add_special_tokens=False)
        if prefix:
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            candidate = candidate[len(prefix_ids) :]
        if not candidate:
            continue
        matches = [
            i
            for i in range(len(input_ids) - len(candidate) + 1)
            if input_ids[i : i + len(candidate)] == candidate
        ]
        if matches:
            return matches[-1] + len(candidate) - 1
    raise ValueError("Could not align statement tokens inside rendered chat prompt")


def build_user_prompt(instruction: str, statement: str) -> str:
    return f"{instruction}\n\nStatement: {statement}"


def validate_prompt_families(
    tokenizer: Any, prompts: dict[str, list[str]], tolerance: int = 2
) -> list[dict[str, int]]:
    counts: list[dict[str, int]] = []
    expected = 5
    if any(len(values) != expected for values in prompts.values()):
        raise ValueError(f"Every prompt family must have exactly {expected} paraphrases")
    for paraphrase_id in range(expected):
        intro = len(
            tokenizer.encode(prompts["introspect"][paraphrase_id], add_special_tokens=False)
        )
        control = len(
            tokenizer.encode(
                prompts["length_control"][paraphrase_id], add_special_tokens=False
            )
        )
        difference = intro - control
        if abs(difference) > tolerance:
            raise ValueError(
                f"Paraphrase pair {paraphrase_id} differs by {difference} model tokens "
                f"(introspect={intro}, length_control={control}, tolerance=±{tolerance})"
            )
        counts.append(
            {
                "paraphrase_id": paraphrase_id,
                "introspect_tokens": intro,
                "length_control_tokens": control,
                "difference": difference,
            }
        )
    return counts


def load_tokenizer(config: dict[str, Any]) -> Any:
    if bool(config["model"].get("local_files_only", False)):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    model = config["model"]
    return AutoTokenizer.from_pretrained(
        model["name"],
        revision=model.get("tokenizer_revision", model["revision"]),
        local_files_only=bool(model.get("local_files_only", False)),
        use_fast=True,
    )


def render(config_path: str) -> None:
    config, root = load_config(config_path)
    identity = artifact_identity(config)
    tokenizer = load_tokenizer(config)
    prompt_path = root / "prompts" / "conditions.yaml"
    prompts = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    conditions = condition_order(prompts)
    token_counts = validate_prompt_families(tokenizer, prompts)
    rendered_dir = resolve(root, config["paths"]["rendered_dir"])
    rendered_dir.mkdir(parents=True, exist_ok=True)
    render_summary: dict[str, Any] = {"length_matching": token_counts, "datasets": {}}

    for dataset_name in config["datasets"]["sources"]:
        processed = resolve(root, config["paths"]["processed_dir"]) / f"{dataset_name}.csv"
        rows = list(csv.DictReader(processed.open(newline="", encoding="utf-8")))
        destination = rendered_dir / f"{dataset_name}.jsonl"
        if destination.exists() and assert_compatible(destination, identity):
            existing_records = []
            record_count = 0
            with destination.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record_count += 1
                    if len(existing_records) < 5:
                        existing_records.append(json.loads(line))
            render_summary["datasets"][dataset_name] = {
                "status": "compatible-existing",
                "records": record_count,
                "examples": len(rows),
                "conditions": len(conditions),
                "paraphrases": 5,
                "sample_prompts": [
                    {
                        key: record[key]
                        for key in (
                            "example_id",
                            "condition",
                            "paraphrase_id",
                            "rendered_prompt",
                            "input_ids",
                            "statement_last_index",
                        )
                    }
                    for record in existing_records
                ],
            }
            continue
        records = []
        for row in rows:
            for condition_id, condition in enumerate(conditions):
                for paraphrase_id, instruction in enumerate(prompts[condition]):
                    user_prompt = build_user_prompt(instruction, row["statement"])
                    messages = [
                        {"role": "system", "content": config["system_prompt"]},
                        {"role": "user", "content": user_prompt},
                    ]
                    rendered = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=bool(
                            config["model"].get("add_generation_prompt", True)
                        ),
                        date_string=str(config["model"]["template_date"]),
                    )
                    input_ids = tokenizer.encode(rendered, add_special_tokens=False)
                    if len(input_ids) > int(config["model"]["max_length"]):
                        raise ValueError(
                            f"Prompt {row['example_id']}/{condition}/{paraphrase_id} has "
                            f"{len(input_ids)} tokens (max={config['model']['max_length']}); "
                            "refusing silent truncation."
                        )
                    statement_last = find_statement_last_token(
                        tokenizer, rendered, row["statement"], input_ids
                    )
                    records.append(
                        {
                            "example_id": row["example_id"],
                            "group_id": row["group_id"],
                            "split": row["split"],
                            "label": int(row["label"]),
                            "condition": condition,
                            "condition_id": condition_id,
                            "prompt_family_id": condition,
                            "paraphrase_id": paraphrase_id,
                            "statement": row["statement"],
                            "rendered_prompt": rendered,
                            "input_ids": input_ids,
                            "statement_last_index": statement_last,
                            "prompt_last_index": len(input_ids) - 1,
                        }
                    )
        rng = random.Random(int(config["seed"]))
        rng.shuffle(records)
        temporary = destination.with_name(destination.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(destination)
        metadata_path(destination).write_text(
            json.dumps(identity, indent=2, sort_keys=True) + "\n"
        )
        render_summary["datasets"][dataset_name] = {
            "records": len(records),
            "examples": len(rows),
            "conditions": len(conditions),
            "paraphrases": 5,
            "sample_prompts": [
                {
                    key: records[i][key]
                    for key in (
                        "example_id",
                        "condition",
                        "paraphrase_id",
                        "rendered_prompt",
                        "input_ids",
                        "statement_last_index",
                    )
                }
                for i in range(min(5, len(records)))
            ],
        }
    update_manifest(
        config,
        root,
        {
            "prompt_file": str(prompt_path.relative_to(root)),
            "prompt_rendering": render_summary,
        },
    )
    print(json.dumps(render_summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    render(args.config)


if __name__ == "__main__":
    main()
