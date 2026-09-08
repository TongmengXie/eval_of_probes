#!/usr/bin/env python3
"""Generate the released IFT semantic vectors without redundant layer passes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
DEFAULT_LAYERS = (0, 3, 6, 9, 12, 15)


def format_prompt(tokenizer, text: str, simple: bool) -> str:
    message = f"Tell me about {text}." if simple else text
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.inference_mode()
def representations(model, tokenizer, text: str, simple: bool, layers: tuple[int, ...]):
    prompt = format_prompt(tokenizer, text, simple)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    outputs = model(**inputs, output_hidden_states=True, use_cache=False)
    token_index = inputs["input_ids"].shape[1] - 1
    # Preserve the released code's indexing exactly: hidden_states[layer], not
    # hidden_states[layer + 1].
    return {
        layer: outputs.hidden_states[layer][0, token_index].detach().cpu()
        for layer in layers
    }


def vector_path(output_dir: Path, concept: str, layer: int) -> Path:
    return output_dir / f"{concept}_{layer}_last.pt"


def save_vector(output_dir: Path, model_name: str, concept: str, layer: int, vector):
    torch.save(
        {
            "vector": vector,
            "model_name": model_name,
            "concept_name": concept,
            "layer": layer,
            "vec_type": "last",
        },
        vector_path(output_dir, concept, layer),
    )


def missing_layers(output_dir: Path, concept: str, layers: tuple[int, ...]):
    return tuple(layer for layer in layers if not vector_path(output_dir, concept, layer).exists())


def generate_simple(model, tokenizer, data, output_dir, layers, allowed):
    concepts = [str(x) for x in data["concept_vector_words"]]
    if allowed is not None:
        concepts = [x for x in concepts if x in allowed]
    pending = {concept: missing_layers(output_dir, concept, layers) for concept in concepts}
    pending = {concept: ls for concept, ls in pending.items() if ls}
    if not pending:
        return 0

    needed_layers = tuple(sorted({layer for ls in pending.values() for layer in ls}))
    baseline_reps = [
        representations(model, tokenizer, str(word), True, needed_layers)
        for word in data["baseline_words"][:50]
    ]
    baseline_means = {
        layer: torch.stack([rep[layer] for rep in baseline_reps]).mean(dim=0)
        for layer in needed_layers
    }

    written = 0
    for index, (concept, concept_layers) in enumerate(pending.items(), start=1):
        reps = representations(model, tokenizer, concept, True, concept_layers)
        for layer in concept_layers:
            save_vector(output_dir, model.name_or_path, concept, layer, reps[layer] - baseline_means[layer])
            written += 1
        if index % 25 == 0 or index == len(pending):
            print(f"simple: {index}/{len(pending)} concepts", flush=True)
    return written


def generate_complex(model, tokenizer, data, output_dir, layers, allowed):
    concepts = list(data)
    if allowed is not None:
        concepts = [x for x in concepts if x in allowed]
    pending = {concept: missing_layers(output_dir, concept, layers) for concept in concepts}
    pending = {concept: ls for concept, ls in pending.items() if ls}

    written = 0
    for index, (concept, concept_layers) in enumerate(pending.items(), start=1):
        positives, negatives = data[concept]
        pos_reps = [representations(model, tokenizer, text, False, concept_layers) for text in positives]
        neg_reps = [representations(model, tokenizer, text, False, concept_layers) for text in negatives]
        for layer in concept_layers:
            pos_mean = torch.stack([rep[layer] for rep in pos_reps]).mean(dim=0)
            neg_mean = torch.stack([rep[layer] for rep in neg_reps]).mean(dim=0)
            save_vector(output_dir, model.name_or_path, concept, layer, pos_mean - neg_mean)
            written += 1
        if index % 10 == 0 or index == len(pending):
            print(f"complex: {index}/{len(pending)} concepts", flush=True)
    return written


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    vendor = root / "vendor" / "IFT-introspection-2092"
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=vendor / "data" / "dataset")
    parser.add_argument("--output-dir", type=Path, default=root / "artifacts" / "vectors" / "llama_1b")
    parser.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    parser.add_argument("--concepts", nargs="+", default=None,
                        help="Optional exact concept-name subset, used by the smoke test.")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    layers = tuple(args.layers)
    allowed = set(args.concepts) if args.concepts else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    simple = json.loads((args.data_dir / "simple_data.json").read_text())
    complex_data = json.loads((args.data_dir / "complex_data.json").read_text())

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir, local_files_only=args.local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
        local_files_only=args.local_files_only,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    started = time.perf_counter()
    written = generate_simple(model, tokenizer, simple, args.output_dir, layers, allowed)
    written += generate_complex(model, tokenizer, complex_data, args.output_dir, layers, allowed)
    elapsed = time.perf_counter() - started
    manifest = {
        "model": args.model,
        "revision": args.revision,
        "layers": list(layers),
        "concept_subset": sorted(allowed) if allowed else None,
        "files_written": written,
        "elapsed_seconds": elapsed,
        "generator": "all-layers-single-forward",
        "released_hidden_state_indexing_preserved": True,
    }
    (args.output_dir / "generation_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

