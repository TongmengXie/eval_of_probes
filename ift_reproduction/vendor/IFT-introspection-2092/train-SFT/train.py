#!/usr/bin/env python3
"""
Online SFT for introspection localization — Llama 3.2 1B with LoRA.

2×2 experimental design:
  --layer_mode  fixed   → inject always at layer 3
                random  → sample uniformly from [0,3,6,9,12,15] each step
  --injection   gaussian          → L2-normalized Gaussian noise
                semantic           → pre-computed steering vector for the concept
                semantic_reasoning → semantic vector; loss over full target including concept name

Training task: 5-sentence localization.
  Each step: sample a concept + 5 sentences, randomly inject into one sentence,
  train the model to predict the correct sentence number (CE on logits "1"–"5").

Eval per epoch (50 held-out concepts, steering vectors):
  - Sentence localization accuracy
  - Strength comparison accuracy
  - MMLU / GSM8K / Winogrande (via lm_eval)

LoRA targets: q/k/v/o_proj (attention) + gate/up/down_proj (MLP).
"""

import sys
import json
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from peft import get_peft_model, LoraConfig, TaskType
from torch.optim import AdamW

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "code" / "utils"))
sys.path.insert(0, str(_ROOT / "code" / "experiments"))

from all_prompts import (
    get_localization_messages,
    get_localization_messages_reasoning,
    get_visible_marker_messages,
    LOCALIZATION_SENTENCES,
)
from model_introspection import get_decoder_layers, get_hidden_size
from noise_utils import sample_gaussian_noise
import eval_introspection
import eval_benchmarks

# ── defaults (overridable via CLI) ───────────────────────────────────────────
DEFAULT_MODEL_ID    = "meta-llama/Llama-3.2-1B-Instruct"
DEFAULT_VEC_DIR     = _ROOT / "data" / "saved_vectors" / "llama_1b"
DEFAULT_AVAIL_LAYERS = [0, 3, 6, 9, 12, 15]
TRAIN_COEFFS   = [1, 2, 5, 10]
N_SENTENCES    = 10
GRAD_ACCUM     = 8
LR             = 2e-4
WEIGHT_DECAY   = 0.01
WARMUP_STEPS   = 50
LORA_RANK      = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.05
LORA_TARGETS   = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]

# Zero-indexed marker position -> zero-indexed output class.  The corresponding
# visible codes are [6, 3, 7, 5, 10, 1, 2, 9, 8, 4].  A fixed derangement keeps
# the base task at chance while preserving the semantic task's ten output tokens.
MARKER_CODEBOOK = (5, 2, 6, 4, 9, 0, 1, 8, 7, 3)
MARKER_RNG_OFFSET = 41_975

EOT_TOKENS = ("<|eot_id|>", "<end_of_turn>", "<|im_end|>", "</s>", "<|end|>")


# ── helpers ───────────────────────────────────────────────────────────────────

def _strip_eot(text: str) -> str:
    stripped = text.rstrip()
    for tok in EOT_TOKENS:
        if stripped.endswith(tok):
            return stripped[: -len(tok)]
    return text


def answer_labels_and_tokens(tokenizer, scheme):
    """Return ten labels with one token per class, failing on ambiguous encodings."""
    labels = (
        [str(index) for index in range(1, N_SENTENCES + 1)]
        if scheme == "numeric"
        else list("ABCDEFGHIJ")
    )
    encoded = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
    invalid = {label: ids for label, ids in zip(labels, encoded) if len(ids) != 1}
    if invalid:
        raise ValueError(f"Answer labels must each be one token; invalid={invalid}")
    return labels, [ids[0] for ids in encoded]


def load_or_create_split(split_file: Path, vec_dir: Path) -> dict:
    if split_file.exists():
        return json.loads(split_file.read_text())

    concepts = sorted(set(
        "_".join(f.stem.split("_")[:-2])
        for f in vec_dir.glob("*.pt")
        if len(f.stem.split("_")) >= 3
    ))
    rng = random.Random(42)
    eval_concepts  = sorted(rng.sample(concepts, 50))
    train_concepts = [c for c in concepts if c not in set(eval_concepts)]

    split = {"eval": eval_concepts, "train": train_concepts}
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps(split, indent=2))
    print(f"Created split → {len(eval_concepts)} eval, {len(train_concepts)} train "
          f"(saved to {split_file})", flush=True)
    return split


def _load_vector(concept: str, layer: int, dtype, device, vec_dir=None):
    """Load, L2-normalize, and reshape steering vector → [1,1,D] or None."""
    p = (vec_dir or DEFAULT_VEC_DIR) / f"{concept}_{layer}_last.pt"
    if not p.exists():
        return None
    data = torch.load(p, weights_only=False, map_location="cpu")
    raw = data["vector"]
    v = raw if isinstance(raw, torch.Tensor) else torch.tensor(raw)
    v = v.float()
    norm = v.norm(p=2)
    if norm > 0:
        v = v / norm
    if v.dim() == 1:
        v = v.unsqueeze(0).unsqueeze(0)
    return v.to(dtype=dtype, device=device)


def _find_sentence_ranges(fmt, sentences, offsets):
    """Shared helper: map SENTENCE {i+1} markers to token index ranges."""
    ranges = []
    for i, s in enumerate(sentences):
        marker = f"SENTENCE {i+1}: {s}"
        sc = fmt.find(marker)
        if sc == -1:
            ranges.append((0, 0))
            continue
        ec = sc + len(marker)
        ts = te = None
        for ti, (cs, ce) in enumerate(offsets.tolist()):
            if ts is None and ce > sc:
                ts = ti
            if cs < ec:
                te = ti + 1
        ranges.append((ts or 0, te or 0))
    return ranges


def _build_prompt(tokenizer, sentences, answer_labels=None):
    """Return (formatted_str, sentence_token_ranges, encoding_dict)."""
    messages = get_localization_messages(sentences, N_SENTENCES, answer_labels)
    fmt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    fmt = _strip_eot(fmt)
    if not fmt.endswith(" "):
        fmt += " "

    enc_off = tokenizer(
        fmt, return_tensors="pt",
        add_special_tokens=False, return_offsets_mapping=True,
    )
    offsets = enc_off["offset_mapping"][0]
    enc = {k: v for k, v in enc_off.items() if k != "offset_mapping"}
    return fmt, _find_sentence_ranges(fmt, sentences, offsets), enc


def _build_visible_marker_prompt(tokenizer, sentences, answer_labels=None):
    """Build the non-introspective, visibly marked control prompt."""
    messages = get_visible_marker_messages(sentences, N_SENTENCES, answer_labels)
    fmt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    fmt = _strip_eot(fmt)
    if not fmt.endswith(" "):
        fmt += " "
    enc_off = tokenizer(
        fmt, return_tensors="pt",
        add_special_tokens=False, return_offsets_mapping=True,
    )
    offsets = enc_off["offset_mapping"][0]
    enc = {k: v for k, v in enc_off.items() if k != "offset_mapping"}
    return fmt, _find_sentence_ranges(fmt, sentences, offsets), enc


def balanced_marker_positions(count, rng):
    """Return independently shuffled, exactly balanced marker positions."""
    positions = [index % N_SENTENCES for index in range(count)]
    rng.shuffle(positions)
    return positions


def _build_prompt_reasoning(tokenizer, sentences, inject_pos, concept_name):
    """Build full prompt with reasoning target for semantic_reasoning condition.
    Returns (fmt, sentence_ranges, encoding_dict, masked_labels).
    masked_labels: -100 everywhere except tokens whose start char falls within
    the {idx} span or the {concept_name} span (loss on those two parts only).
    """
    messages = get_localization_messages(sentences, N_SENTENCES)
    fmt_partial = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    fmt_partial = _strip_eot(fmt_partial)
    if not fmt_partial.endswith(" "):
        fmt_partial += " "

    idx_str   = str(inject_pos + 1)
    connector = " and the concept of the injection is "
    fmt_full  = fmt_partial + idx_str + connector + concept_name + "."

    enc_off = tokenizer(
        fmt_full, return_tensors="pt",
        add_special_tokens=False, return_offsets_mapping=True,
    )
    offsets = enc_off["offset_mapping"][0].tolist()
    enc = {k: v for k, v in enc_off.items() if k != "offset_mapping"}

    ranges = _find_sentence_ranges(fmt_full, sentences, enc_off["offset_mapping"][0])

    # Character spans of the two target parts
    idx_start     = len(fmt_partial)
    idx_end       = idx_start + len(idx_str)
    concept_start = idx_end + len(connector)
    concept_end   = concept_start + len(concept_name)

    seq_len = enc["input_ids"].shape[1]
    masked_labels = torch.full((seq_len,), -100, dtype=torch.long)
    for ti, (cs, _) in enumerate(offsets):
        if idx_start <= cs < idx_end or concept_start <= cs < concept_end:
            masked_labels[ti] = enc["input_ids"][0, ti]

    return fmt_full, ranges, enc, masked_labels


def _make_hook(t_start, t_end, vector, coeff):
    """Forward hook: add coeff*vector to hidden states at positions [t_start, t_end)."""
    def fn(module, input, output):
        hs = output[0] if isinstance(output, tuple) else output
        steer = vector.to(device=hs.device, dtype=hs.dtype).detach()
        B, T, D = hs.shape
        s, e = max(0, t_start), min(t_end, T)
        if s >= e:
            return output
        delta = coeff * steer.expand(B, e - s, -1)
        hs = hs.clone()
        hs[:, s:e, :] += delta
        return (hs,) + output[1:] if isinstance(output, tuple) else hs
    return fn


# ── training ──────────────────────────────────────────────────────────────────

def train_epoch(
    model, tokenizer, decoder_layers, train_concepts,
    layer_mode, injection_type,
    concepts_per_epoch, n_trials,
    optimizer, scheduler, device, dtype,
    avail_layers=None, vec_dir=None, marker_rng=None, answer_scheme="numeric",
):
    model.train()

    sampled = random.sample(train_concepts, min(concepts_per_epoch, len(train_concepts)))

    answer_labels, answer_token_ids = answer_labels_and_tokens(tokenizer, answer_scheme)
    prompt_labels = None if answer_scheme == "numeric" else answer_labels
    hidden_dim = get_hidden_size(model)

    total_loss = 0.0
    n_steps = 0
    optimizer.zero_grad()

    pbar = tqdm(total=len(sampled) * n_trials, desc="train", leave=False, ncols=90)

    marker_positions = None
    if injection_type == "visible_marker_control":
        if marker_rng is None:
            raise ValueError("visible_marker_control requires a dedicated marker RNG")
        marker_positions = iter(
            balanced_marker_positions(len(sampled) * n_trials, marker_rng)
        )

    for concept in sampled:
        for _ in range(n_trials):
            coeff = float(random.choice(TRAIN_COEFFS))
            layers    = avail_layers or DEFAULT_AVAIL_LAYERS
            inj_layer = 3 if layer_mode == "fixed" else random.choice(layers)

            # Get injection vector
            if injection_type == "gaussian":
                v = sample_gaussian_noise(hidden_dim, device=device, dtype=dtype)
                v = v.unsqueeze(0).unsqueeze(0)
            else:
                v = _load_vector(concept, inj_layer, dtype, device, vec_dir=vec_dir)
                if v is None:
                    pbar.update(1)
                    continue

            sentences  = random.sample(LOCALIZATION_SENTENCES, N_SENTENCES)
            inject_pos = random.randint(0, N_SENTENCES - 1)

            if injection_type == "semantic_reasoning":
                _, ranges, enc, masked_labels = _build_prompt_reasoning(
                    tokenizer, sentences, inject_pos, concept
                )
                if masked_labels.max() == -100:  # no labeled tokens found
                    pbar.update(1)
                    continue
            elif injection_type == "visible_marker_control":
                marker_pos = next(marker_positions)
                marked_sentences = list(sentences)
                marked_sentences[marker_pos] = "[MARKED] " + marked_sentences[marker_pos]
                _, ranges, enc = _build_visible_marker_prompt(tokenizer, marked_sentences, prompt_labels)
                masked_labels = None
            else:
                _, ranges, enc = _build_prompt(tokenizer, sentences, prompt_labels)
                masked_labels = None

            t_s, t_e = ranges[inject_pos]
            if t_s == t_e:
                pbar.update(1)
                continue

            enc = {k: val.to(device) for k, val in enc.items()}

            hook = decoder_layers[inj_layer].register_forward_hook(
                _make_hook(t_s, t_e, v, coeff)
            )
            try:
                outputs = model(**enc)
            finally:
                hook.remove()

            if injection_type == "semantic_reasoning":
                # Shift: logit at t predicts token t+1
                shift_logits = outputs.logits[0, :-1, :]          # [T-1, V]
                shift_labels = masked_labels[1:].to(device)        # [T-1]
                loss = F.cross_entropy(
                    shift_logits, shift_labels, ignore_index=-100
                ) / GRAD_ACCUM
            else:
                last_logits  = outputs.logits[0, -1, :]
                answer_logits = torch.stack([last_logits[token] for token in answer_token_ids])
                target_class = (
                    MARKER_CODEBOOK[marker_pos]
                    if injection_type == "visible_marker_control"
                    else inject_pos
                )
                target = torch.tensor(target_class, device=device)
                loss = F.cross_entropy(answer_logits.unsqueeze(0), target.unsqueeze(0)) / GRAD_ACCUM

            # Gradient checkpointing recomputes the forward pass during backward.
            # Re-register the injection so that recomputation matches the forward.
            backward_hook = decoder_layers[inj_layer].register_forward_hook(
                _make_hook(t_s, t_e, v, coeff)
            )
            try:
                loss.backward()
            finally:
                backward_hook.remove()
            total_loss += loss.item() * GRAD_ACCUM
            n_steps += 1

            if n_steps % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            pbar.update(1)

    pbar.close()

    # flush any remaining accumulated gradients
    if n_steps % GRAD_ACCUM != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    return total_loss / max(n_steps, 1)


@torch.inference_mode()
def eval_visible_marker_control(
    model, tokenizer, decoder_layers, eval_concepts, n_trials, device, dtype,
    vec_dir, avail_layers, seed, answer_scheme="numeric",
):
    """Held-out accuracy for the learnable non-introspective control task."""
    rng = random.Random(seed + MARKER_RNG_OFFSET + 1)
    answer_labels, answer_token_ids = answer_labels_and_tokens(tokenizer, answer_scheme)
    prompt_labels = None if answer_scheme == "numeric" else answer_labels
    marker_positions = iter(
        balanced_marker_positions(len(eval_concepts) * n_trials, rng)
    )
    hits = []
    pred_counts = [0] * N_SENTENCES
    model.eval()
    for concept in eval_concepts:
        for _ in range(n_trials):
            layer = rng.choice(avail_layers)
            coeff = float(rng.choice(TRAIN_COEFFS))
            vector = _load_vector(concept, layer, dtype, device, vec_dir=vec_dir)
            if vector is None:
                continue
            sentences = rng.sample(LOCALIZATION_SENTENCES, N_SENTENCES)
            inject_pos = rng.randint(0, N_SENTENCES - 1)
            marker_pos = next(marker_positions)
            marked_sentences = list(sentences)
            marked_sentences[marker_pos] = "[MARKED] " + marked_sentences[marker_pos]
            _, ranges, enc = _build_visible_marker_prompt(tokenizer, marked_sentences, prompt_labels)
            enc = {key: value.to(device) for key, value in enc.items()}
            t_start, t_end = ranges[inject_pos]
            if t_start == t_end:
                continue
            hook = decoder_layers[layer].register_forward_hook(
                _make_hook(t_start, t_end, vector, coeff)
            )
            try:
                output = model(**enc)
            finally:
                hook.remove()
            logits = output.logits[0, -1, :]
            code_logits = torch.stack([logits[token] for token in answer_token_ids])
            prediction = int(code_logits.argmax().item())
            target = MARKER_CODEBOOK[marker_pos]
            pred_counts[prediction] += 1
            hits.append(int(prediction == target))
    return {
        "mean_accuracy": float(np.mean(hits)) if hits else float("nan"),
        "trials": len(hits),
        "pred_label_counts": pred_counts,
        "codebook_labels": [answer_labels[value] for value in MARKER_CODEBOOK],
        "chance": 1.0 / N_SENTENCES,
    }


# ── eval wrapper ──────────────────────────────────────────────────────────────

def run_full_eval(
    model, tokenizer, eval_concepts, bench_limit, device, n_intros_trials=10,
    vec_dir=None, control_mode=None, decoder_layers=None, dtype=None,
    avail_layers=None, seed=42, answer_scheme="numeric", skip_benchmarks=False,
):
    print("  [eval] localization …", flush=True)
    loc = eval_introspection.eval_localization(
        model, tokenizer, eval_concepts, n_trials=n_intros_trials, device=device,
        verbose=True, vec_dir=vec_dir, answer_scheme=answer_scheme,
        eval_layers=avail_layers,
    )
    print(f"         mean_acc = {loc['mean_accuracy']:.4f}", flush=True)
    print(f"         by_layer : { {k: f'{v:.3f}' for k,v in sorted(loc['by_layer'].items())} }", flush=True)
    print(f"         by_coeff : { {k: f'{v:.3f}' for k,v in sorted(loc['by_coeff'].items())} }", flush=True)

    print("  [eval] strength comparison …", flush=True)
    sc = eval_introspection.eval_strength_comparison(
        model, tokenizer, eval_concepts, n_trials=n_intros_trials, device=device,
        verbose=True, vec_dir=vec_dir, eval_layers=avail_layers,
    )
    print(f"         mean_acc = {sc['mean_accuracy']:.4f}", flush=True)
    print(f"         by_layer : { {k: f'{v:.3f}' for k,v in sorted(sc['by_layer'].items())} }", flush=True)
    print(f"         by_pair  : { {k: f'{v:.3f}' for k,v in sorted(sc['by_pair'].items())} }", flush=True)

    if skip_benchmarks:
        print("  [eval] optional benchmark suites skipped", flush=True)
        bench = {"mmlu_acc": float("nan"), "gsm8k_acc": float("nan"), "winogrande_acc": float("nan")}
    else:
        print("  [eval] benchmarks (MMLU / GSM8K / Winogrande) …", flush=True)
        bench = eval_benchmarks.eval_benchmarks(model, tokenizer, limit=bench_limit)
        print(f"         MMLU={bench['mmlu_acc']:.4f}  GSM8K={bench['gsm8k_acc']:.4f}  "
              f"Winogrande={bench['winogrande_acc']:.4f}", flush=True)

    collapsed = False
    try:
        pred_counts = loc.get("pred_label_counts")
        chance = 0.1
        if pred_counts:
            total = sum(pred_counts) or 1
            top = max(pred_counts) / total
            if loc.get("mean_accuracy", 1) <= chance + 1e-6 and top > 0.80:
                collapsed = True
                print("!!! COLLAPSE DETECTED !!!", flush=True)
    except Exception:
        collapsed = False
    result = {
        "localization":  loc,
        "strength":      sc,
        "benchmarks":    bench,
        "collapsed":     collapsed,
    }
    if control_mode == "visible_marker_control":
        print("  [eval] visible-marker code control …", flush=True)
        marker = eval_visible_marker_control(
            model, tokenizer, decoder_layers, eval_concepts, n_intros_trials,
            device, dtype, vec_dir, avail_layers, seed, answer_scheme,
        )
        print(f"         mean_acc = {marker['mean_accuracy']:.4f}", flush=True)
        result["visible_marker_control"] = marker
    return result


def save_epoch(out_dir: Path, epoch: int, metrics: dict, model=None, save_adapters: bool = False):
    epoch_dir = out_dir / f"epoch_{epoch:02d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    (epoch_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if save_adapters and model is not None:
        adapter_dir = epoch_dir / "adapter"
        model.save_pretrained(adapter_dir)
        print(f"  Saved adapter → {adapter_dir}", flush=True)


def _adapters_complete(out_dir: Path, n_epochs: int) -> bool:
    for e in range(n_epochs + 1):
        if not (out_dir / f"epoch_{e:02d}" / "adapter").exists():
            return False
    return True


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer_mode", choices=["fixed", "random"], required=True,
                        help="'fixed' = always layer 3; 'random' = sample each step")
    parser.add_argument("--injection",
                        choices=["gaussian", "semantic", "semantic_reasoning", "visible_marker_control"],
                        required=True,
                        help=("gaussian=noise; semantic=steering vec; "
                              "semantic_reasoning=steering vec + concept name target; "
                              "visible_marker_control=semantic exposure + text-only target"))
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--concepts_per_epoch", type=int, default=100,
                        help="Training concepts sampled per epoch")
    parser.add_argument("--n_trials", type=int, default=20,
                        help="Training examples per concept per epoch")
    parser.add_argument("--n_eval_trials", type=int, default=10,
                        help="Eval trials per (concept, layer, coeff) combination")
    parser.add_argument("--skip_benchmarks", action="store_true")
    parser.add_argument("--bench_limit", type=int, default=500,
                        help="Examples per benchmark task (per subtask for MMLU)")
    parser.add_argument("--split_file", type=str, default=None,
                        help="Path to concept_split.json (created if absent)")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID,
                        help="HuggingFace model ID")
    parser.add_argument("--model_revision", type=str, default=None)
    parser.add_argument("--model_cache_dir", type=str, default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--vec_dir", type=str, default=None,
                        help="Directory of pre-computed steering vectors (default: llama_1b)")
    parser.add_argument("--avail_layers", type=int, nargs="+", default=None,
                        help="Layers that have steering vectors (default: auto-detect from vec_dir)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--answer_scheme", choices=["numeric", "letters"], default="numeric",
                        help="Single-token output labels; use letters for Qwen")
    parser.add_argument("--val_split_key", type=str, default=None)
    parser.add_argument("--grad_ckpt", action="store_true",
                        help="Enable gradient checkpointing (reduces VRAM at cost of ~20% speed)")
    parser.add_argument("--save_adapters", action="store_true",
                        help="Save LoRA adapter checkpoint each epoch (for post-hoc test eval)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Resolve model / vector directory / available layers
    MODEL_ID    = args.model_id
    VEC_DIR     = Path(args.vec_dir) if args.vec_dir else DEFAULT_VEC_DIR
    if args.avail_layers:
        AVAIL_LAYERS = args.avail_layers
    else:
        # Auto-detect from saved vector filenames
        detected = sorted(set(
            int(f.stem.split("_")[-2])
            for f in VEC_DIR.glob("*.pt")
            if f.stem.split("_")[-2].isdigit()
        ))
        AVAIL_LAYERS = detected if detected else DEFAULT_AVAIL_LAYERS
    print(f"Model      : {MODEL_ID}", flush=True)
    print(f"Vec dir    : {VEC_DIR}", flush=True)
    print(f"Layers     : {AVAIL_LAYERS}", flush=True)

    out_dir    = Path(args.output_dir)

    # Skip-if-complete: if all epochs are already saved, nothing to do.
    all_metrics_path = out_dir / "all_metrics.json"
    if all_metrics_path.exists():
        existing = json.loads(all_metrics_path.read_text())
        metrics_done = len(existing) >= args.epochs + 1
        adapters_done = (not args.save_adapters) or _adapters_complete(out_dir, args.epochs)
        if metrics_done and adapters_done:
            print(f"Already complete ({len(existing)} epochs, adapters={args.save_adapters}). Skipping.", flush=True)
            return
        if metrics_done and not adapters_done:
            print("Metrics exist but adapters missing — re-running to export adapters.", flush=True)

    split_file = Path(args.split_file) if args.split_file else Path(__file__).parent / "concept_split.json"
    split      = load_or_create_split(split_file, VEC_DIR)
    train_concepts = split["train"]
    if getattr(args, "val_split_key", None):
        eval_concepts = split[args.val_split_key]
        print(f"Per-epoch eval uses split[{args.val_split_key!r}]", flush=True)
    else:
        eval_concepts = split.get("eval") or split.get("val")

    out_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "model_id": MODEL_ID,
        "model_revision": args.model_revision,
        "vector_dir": str(VEC_DIR),
        "split_file": str(split_file),
        "layers": AVAIL_LAYERS,
        "layer_mode": args.layer_mode,
        "injection": args.injection,
        "answer_scheme": args.answer_scheme,
        "seed": args.seed,
        "epochs": args.epochs,
        "concepts_per_epoch": args.concepts_per_epoch,
        "trials_per_concept": args.n_trials,
        "evaluation_trials": args.n_eval_trials,
        "skip_benchmarks": args.skip_benchmarks,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2)
    )

    print(f"Layer mode : {args.layer_mode}", flush=True)
    print(f"Injection  : {args.injection}", flush=True)
    print(f"Answers    : {args.answer_scheme}", flush=True)
    print(f"Train pool : {len(train_concepts)} concepts", flush=True)
    print(f"Eval pool  : {len(eval_concepts)} concepts", flush=True)
    print(f"Output dir : {out_dir}", flush=True)

    # ── load model ────────────────────────────────────────────────────────────
    print("\nLoading model …", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=args.model_revision,
        cache_dir=args.model_cache_dir,
        local_files_only=args.local_files_only,
    )
    answer_labels_and_tokens(tokenizer, args.answer_scheme)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=args.model_revision,
        cache_dir=args.model_cache_dir,
        local_files_only=args.local_files_only,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    if args.grad_ckpt:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing: ON", flush=True)
    model.print_trainable_parameters()

    device     = next(model.parameters()).device
    dtype      = torch.bfloat16
    dec_layers = get_decoder_layers(model)
    n_layers   = len(dec_layers)
    print(f"Model layers: {n_layers}", flush=True)

    # ── optimizer + scheduler ─────────────────────────────────────────────────
    steps_per_epoch = (args.concepts_per_epoch * args.n_trials) // GRAD_ACCUM
    total_steps     = steps_per_epoch * args.epochs

    effective_lr = args.lr if getattr(args, 'lr', None) is not None else LR
    print(f"Learning rate: {effective_lr}", flush=True)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=effective_lr, weight_decay=WEIGHT_DECAY,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(WARMUP_STEPS, total_steps // 10),
        num_training_steps=total_steps,
    )

    all_metrics = []
    marker_rng = random.Random(args.seed + MARKER_RNG_OFFSET)

    # ── epoch 0: baseline (no training) ──────────────────────────────────────
    print("\n=== Epoch 0 — baseline ===", flush=True)
    metrics = run_full_eval(
        model, tokenizer, eval_concepts, args.bench_limit, device,
        args.n_eval_trials, vec_dir=VEC_DIR, control_mode=args.injection,
        decoder_layers=dec_layers, dtype=dtype, avail_layers=AVAIL_LAYERS,
        seed=args.seed, answer_scheme=args.answer_scheme, skip_benchmarks=args.skip_benchmarks,
    )
    metrics["epoch"] = 0
    metrics["answer_scheme"] = args.answer_scheme
    metrics["train_loss"] = None
    all_metrics.append(metrics)
    save_epoch(out_dir, 0, metrics, model=model, save_adapters=args.save_adapters)
    (out_dir / "all_metrics.json").write_text(json.dumps(all_metrics, indent=2))

    # ── training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===", flush=True)

        mean_loss = train_epoch(
            model, tokenizer, dec_layers, train_concepts,
            args.layer_mode, args.injection,
            args.concepts_per_epoch, args.n_trials,
            optimizer, scheduler, device, dtype,
            avail_layers=AVAIL_LAYERS, vec_dir=VEC_DIR,
            marker_rng=marker_rng, answer_scheme=args.answer_scheme,
        )
        print(f"  Train loss: {mean_loss:.4f}", flush=True)

        metrics = run_full_eval(
            model, tokenizer, eval_concepts, args.bench_limit, device,
            args.n_eval_trials, vec_dir=VEC_DIR, control_mode=args.injection,
            decoder_layers=dec_layers, dtype=dtype, avail_layers=AVAIL_LAYERS,
            seed=args.seed, answer_scheme=args.answer_scheme, skip_benchmarks=args.skip_benchmarks,
        )
        metrics["epoch"] = epoch
        metrics["answer_scheme"] = args.answer_scheme
        metrics["train_loss"] = mean_loss
        all_metrics.append(metrics)
        save_epoch(out_dir, epoch, metrics, model=model, save_adapters=args.save_adapters)
        (out_dir / "all_metrics.json").write_text(json.dumps(all_metrics, indent=2))

    print(f"\nDone. Results → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
