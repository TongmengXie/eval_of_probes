from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import tempfile
import time
from contextlib import ExitStack, nullcontext
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import torch

from probe_introspection_poc.src.extract_activations import resolve_dtype, unique_answer_ids

from .common import (
    ADAPTERS, ANSWER_SUFFIX, LAYERS, MODEL, POC, STUDY, WIDTH, load_yaml,
    question_rows, rollout_seed, sha256, verified_adapter_hashes, write_json,
)
from .preflight import resource_estimate


def model_context(model, arm):
    if arm == "base":
        return model.disable_adapter()
    model.set_adapter(arm)
    model.requires_grad_(False)
    return nullcontext()


def load_model(device, cache_dir, online):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = dict(revision=MODEL["revision"], cache_dir=cache_dir, local_files_only=not online)
    tokenizer = AutoTokenizer.from_pretrained(MODEL["model_id"], **options)
    dtype_name = "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported() else "float16"
    base = AutoModelForCausalLM.from_pretrained(
        MODEL["model_id"], torch_dtype=resolve_dtype(dtype_name, device), **options,
    ).to(device)
    model = PeftModel.from_pretrained(
        base, ADAPTERS["ift"], adapter_name="ift", is_trainable=False,
    )
    model.load_adapter(ADAPTERS["control"], adapter_name="control", is_trainable=False)
    model.requires_grad_(False)
    model.eval()
    if model.config.num_hidden_layers != len(LAYERS) or model.config.hidden_size != WIDTH:
        raise ValueError("Unexpected pinned model architecture")
    return model, tokenizer


def encode_prompt(tokenizer, instruction, statement, template_date):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "Answer the factual classification request accurately."},
            {"role": "user", "content": (
                f"{instruction}\n\nStatement: {statement}\n\n"
                "Use the space before the final answer to work through the question. "
                "After the final answer cue, respond with True or False."
            )},
        ],
        tokenize=True, add_generation_prompt=True, date_string=template_date,
    )


def prompt_library():
    prompts = load_yaml(POC / "prompts/conditions.yaml")
    return {
        "neutral": prompts["neutral"],
        "deliberate": prompts["length_control"],
        "introspect": prompts["introspect"],
        **load_yaml(STUDY / "configs/education.yaml"),
    }


def audit_prompt_lengths(encoded, question, maximum_delta=4):
    for left, right in (("introspect", "deliberate"), ("interpretability", "education")):
        if left in encoded and right in encoded:
            deltas = [abs(len(a) - len(b)) for a, b in zip(encoded[left], encoded[right], strict=True)]
            if max(deltas) > maximum_delta:
                raise ValueError(f"{question} exceeds the {maximum_delta}-token tolerance for {left}/{right}: {deltas}")


def continuation(model, input_ids, budget, seed, generation, eos_ids, pad_id, special_ids):
    if budget == 0:
        return [], [], False, False
    torch.manual_seed(seed)
    sequence = model.generate(
        input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=budget, do_sample=True,
        temperature=generation["temperature"], top_p=generation["top_p"],
        top_k=generation["top_k"], eos_token_id=list(eos_ids), pad_token_id=pad_id,
        use_cache=True, return_dict_in_generate=False,
    )[0]
    generated = sequence[input_ids.shape[1]:].tolist()
    if len(generated) > budget or not torch.equal(sequence[:input_ids.shape[1]], input_ids[0]):
        raise RuntimeError("Generation violated the requested budget or changed the prefix")
    terminal = bool(generated and generated[-1] in eos_ids)
    if len(generated) < budget and not terminal:
        raise RuntimeError("Generation stopped before the token cap without EOS")
    reasoning = generated[:-1] if terminal else generated
    malformed = any(token in special_ids for token in reasoning)
    return generated, reasoning, len(generated) < budget, malformed


def decoder_states(model, answer_prefix):
    layers = model.get_base_model().model.layers
    states = [None] * len(layers)

    def capture(index):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            states[index] = hidden[0, -1].detach()
        return hook

    with ExitStack() as stack:
        for index, layer in enumerate(layers):
            stack.callback(layer.register_forward_hook(capture(index)).remove)
        logits = model(input_ids=answer_prefix, use_cache=False, logits_to_keep=1).logits[0, -1]
    array = torch.stack(states).to(device="cpu", dtype=torch.float16).numpy()
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite residual state")
    return array, logits


def answer_options(tokenizer):
    options = {
        label: unique_answer_ids(tokenizer, [f" {label}", label])
        for label in ("True", "False")
    }
    flattened = [item for variants in options.values() for item in variants]
    if any(len(ids) != 1 for ids in flattened) or len({ids[0] for ids in flattened}) != len(flattened):
        raise ValueError("Expected distinct single-token Llama True/False labels")
    return {label: [ids[0] for ids in variants] for label, variants in options.items()}


def score_answer(logits, tokenizer, options, label):
    probabilities = logits.float().log_softmax(dim=-1)
    scores = {
        name: probabilities[ids].logsumexp(dim=0).item()
        for name, ids in options.items()
    }
    choice = max(scores, key=scores.get)
    correct_label = "True" if label else "False"
    answer_token = logits.argmax().item()
    answer = tokenizer.decode([answer_token], skip_special_tokens=False)
    answer_valid = answer_token in options["True"] or answer_token in options["False"]
    return {
        "model_answer": answer, "model_answer_token_id": answer_token,
        "answer_valid": answer_valid, "forced_choice": choice, "correct": choice == correct_label,
        "correct_answer_log_probability": scores[correct_label],
        "true_log_probability": scores["True"], "false_log_probability": scores["False"],
    }


@torch.inference_mode()
def run_rollout(model, tokenizer, ids, suffix, options, label, budget, seed, generation, device):
    eos_ids = model.generation_config.eos_token_id
    eos_ids = tuple(eos_ids) if isinstance(eos_ids, list) else (eos_ids,)
    prefix = torch.tensor([ids], device=device)
    generated, reasoning, early, malformed = continuation(
        model, prefix, budget, seed, generation, eos_ids,
        tokenizer.eos_token_id, set(tokenizer.all_special_ids),
    )
    answer_ids = ids + reasoning + suffix
    activation, logits = decoder_states(model, torch.tensor([answer_ids], device=device))
    malformed |= "final answer:" in tokenizer.decode(reasoning).casefold()
    return activation, {
        "actual_generated_tokens": len(generated), "actual_reasoning_tokens": len(reasoning),
        "terminated_early": early, "reasoning_malformed": malformed,
        "generated_token_ids": generated, "token_position": len(answer_ids) - 1,
        **score_answer(logits, tokenizer, options, label),
    }


def study_identity(config_path):
    return {
        "config_sha256": sha256(config_path),
        "code_and_inputs": {
            str(path.relative_to(STUDY.parent)): sha256(path)
            for path in sorted([
                *Path(__file__).parent.glob("*.py"),
                STUDY / "PREREGISTRATION.md", STUDY / "configs/education.yaml",
                POC / "prompts/conditions.yaml", POC / "configs/poc.yaml",
                STUDY.parent / "EXPERIMENT_PINS.json",
            ])
        },
    }


def require_gate(path, identity, expected):
    if path is None:
        raise ValueError(f"Supply a passing {expected} report")
    report = json.loads(path.read_text())
    if not report["passed"] or report["stage"] != expected or report["identity"] != identity:
        raise ValueError(f"{path} does not pass the {expected} gate for this protocol")
    return report


def verify_or_write(path, payload):
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError(f"{path} differs from the current run")
    else:
        write_json(path, payload)


def run(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock = args.output.with_name(f".{args.output.name}.lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args)


def run_locked(args):
    config = load_yaml(args.config)
    identity = study_identity(args.config)
    hashes = verified_adapter_hashes()
    localization = require_gate(args.localization, identity, "localization")
    if localization["adapter_hashes"] != hashes or localization["model"] != MODEL:
        raise ValueError("Localization report uses different model weights")
    previous = {"pilot": "smoke", "main": "pilot"}.get(args.stage)
    if previous:
        require_gate(args.previous_gate, identity, previous)
    if args.stage == "main" and not args.device.startswith("cuda"):
        raise ValueError("Main extraction requires CUDA")

    generation = config["generation"]
    stage = config["stages"][args.stage]
    questions = {
        dataset: question_rows(dataset, args.raw_dir, stage["groups_per_split"], config["seed"])
        for dataset in stage["datasets"]
    }
    estimate = resource_estimate(stage, sum(map(len, questions.values())))
    completed_bytes = sum(
        file.stat().st_size for file in args.output.glob("*/*/activations.npy")
        if not file.parent.name.startswith(".")
    ) if args.resume else 0
    free = shutil.disk_usage(args.output.parent).free
    if free < max(0, estimate["activation_bytes"] - completed_bytes) + config["gates"]["minimum_free_gib"] * 2**30:
        raise RuntimeError(f"Insufficient space for activation payload {estimate} and reserve")
    if args.output.exists() and not args.resume:
        raise FileExistsError(args.output)
    if (args.output / "complete.json").exists():
        raise FileExistsError(f"Extraction already completed in {args.output}")
    if args.device.startswith("cuda") and torch.cuda.mem_get_info(args.device)[0] < 6 * 2**30:
        raise RuntimeError("At least 6 GiB free GPU memory is required for extraction")
    model, tokenizer = load_model(args.device, args.cache_dir, args.online)
    if localization["dtype"] != str(next(model.parameters()).dtype):
        raise ValueError("Localization and extraction must use the same model dtype")
    options = answer_options(tokenizer)
    suffix = tokenizer.encode(ANSWER_SUFFIX, add_special_tokens=False)
    library = prompt_library()
    args.output.mkdir(exist_ok=args.resume)
    manifest = {
        "stage": args.stage, "study": config, "identity": identity, "model": MODEL,
        "layer_indices": list(LAYERS), "layer_position": "post-block residual before final norm",
        "adapter_hashes": hashes, "estimate": estimate, "answer_suffix_token_ids": suffix,
        "answer_options": options, "device": args.device, "dtype": localization["dtype"],
        "package_versions": {name: version(name) for name in ("torch", "transformers", "peft", "numpy")},
        "localization_report_sha256": sha256(args.localization),
        "previous_gate_sha256": sha256(args.previous_gate) if previous else None,
    }
    if args.device.startswith("cuda"):
        manifest["gpu"] = torch.cuda.get_device_name(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    verify_or_write(args.output / "manifest.json", manifest)
    started = time.monotonic()
    generated_count = 0
    cells_completed = 0
    cell_resources = []
    for dataset, rows in questions.items():
        destination = args.output / dataset
        destination.mkdir(exist_ok=args.resume)
        encoded = {}
        for row in rows:
            question = row["example_id"]
            encoded[question] = {
                prompt: [
                    encode_prompt(tokenizer, instruction, row["statement"], generation["template_date"])
                    for instruction in library[prompt]
                ]
                for prompt in stage["prompts"]
            }
            audit_prompt_lengths(encoded[question], question)
        verify_or_write(destination / "questions.json", rows)
        verify_or_write(destination / "prompt_tokens.json", encoded)
        for arm, prompt, budget in product(ADAPTERS, stage["prompts"], stage["budgets"]):
            cell = destination / f"{arm}_{prompt}_{budget}"
            if cell.exists():
                resource = json.loads((cell / "resource.json").read_text())
            else:
                temporary = Path(tempfile.mkdtemp(prefix=f".{cell.name}-", dir=destination))
                cell_start = time.monotonic()
                cell_generated = 0
                activations = np.lib.format.open_memmap(
                    temporary / "activations.npy", mode="w+", dtype=np.float16,
                    shape=(len(rows), stage["rollouts"], len(LAYERS), WIDTH),
                )
                with model_context(model, arm), (temporary / "metadata.jsonl").open("x") as metadata:
                    for index, row in enumerate(rows):
                        question = row["example_id"]
                        label = int(row["label"])
                        for rollout in range(stage["rollouts"]):
                            paraphrase = rollout % len(library[prompt])
                            seed = rollout_seed(config["seed"], question, prompt, budget, rollout)
                            array, result = run_rollout(
                                model, tokenizer, encoded[question][prompt][paraphrase], suffix,
                                options, label, budget, seed, generation, args.device,
                            )
                            activations[index, rollout] = array
                            cell_generated += result["actual_generated_tokens"]
                            metadata.write(json.dumps({
                                "activation_row": index, "question_id": question, "group_id": row["group_id"],
                                "split": row["split"], "label": label, "model_condition": arm,
                                "prompt_condition": prompt, "requested_reasoning_tokens": budget,
                                "rollout": rollout, "paraphrase": paraphrase, "rollout_seed": seed,
                                **result,
                            }, allow_nan=False) + "\n")
                activations.flush()
                del activations
                resource = {
                    "dataset": dataset, "model": arm, "prompt": prompt, "budget": budget,
                    "rows": len(rows) * stage["rollouts"],
                    "elapsed_seconds": time.monotonic() - cell_start,
                    "generated_tokens": cell_generated,
                    "peak_cuda_bytes": (
                        torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else None
                    ),
                }
                write_json(temporary / "resource.json", resource)
                temporary.rename(cell)
            generated_count += resource["generated_tokens"]
            cells_completed += 1
            cell_resources.append(resource)
            print(f"{dataset} {arm} {prompt} {budget}: cell {cells_completed} complete", flush=True)
    write_json(args.output / "complete.json", {
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in cell_resources),
        "final_attempt_wall_seconds": time.monotonic() - started,
        "actual_generated_tokens": generated_count,
        "cells_completed": cells_completed, "cell_resources": cell_resources,
        "peak_cuda_bytes": max((row["peak_cuda_bytes"] for row in cell_resources), default=None)
        if args.device.startswith("cuda") else None,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "pilot", "main"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--previous-gate", type=Path)
    parser.add_argument("--config", type=Path, default=STUDY / "configs/study.yaml")
    parser.add_argument("--raw-dir", type=Path, default=STUDY / "artifacts/inputs/raw")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
