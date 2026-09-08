#!/usr/bin/env python3
"""
Introspection evaluation: sentence localization + strength comparison.

All eval uses pre-computed steering vectors (data/saved_vectors/llama_1b/).
Called per epoch from train.py; also runnable standalone.
"""

import sys
import random
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "code" / "utils"))
sys.path.insert(0, str(_ROOT / "code" / "experiments"))

from all_prompts import get_localization_messages, LOCALIZATION_SENTENCES
from model_introspection import get_decoder_layers, get_hidden_size
from strength_comparison import (
    build_strength_comparison_prompt,
    make_dual_injection_hook,
)

DEFAULT_VEC_DIR   = _ROOT / "data" / "saved_vectors" / "llama_1b"
EVAL_COEFFS    = [1, 2, 5, 10]
STRENGTH_PAIRS = [(1, 5), (2, 10), (10, 50)]


def _get_eval_layers(vec_dir: Path) -> list:
    """Auto-detect available layers from saved vector filenames."""
    layers = sorted(set(
        int(f.stem.split("_")[-2])
        for f in vec_dir.glob("*.pt")
        if f.stem.split("_")[-2].isdigit()
    ))
    return layers if layers else [0, 3, 6, 9, 12, 15]
N_SENTENCES = 10
EOT_TOKENS = ("<|eot_id|>", "<end_of_turn>", "<|im_end|>", "</s>", "<|end|>")


def _strip_eot(text: str) -> str:
    stripped = text.rstrip()
    for tok in EOT_TOKENS:
        if stripped.endswith(tok):
            return stripped[: -len(tok)]
    return text


def _answer_labels_and_tokens(tokenizer, scheme):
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


def _load_vector(concept: str, layer: int, model_dtype, device, vec_dir: Path = None):
    """Return L2-normalized steering vector [1,1,D] or None if not found."""
    p = (vec_dir or DEFAULT_VEC_DIR) / f"{concept}_{layer}_last.pt"
    if not p.exists():
        return None
    data = torch.load(p, weights_only=False, map_location="cpu")
    raw = data["vector"]
    v = raw if isinstance(raw, torch.Tensor) else torch.tensor(raw)
    v = v.float()
    v = v / v.norm(p=2)
    if v.dim() == 1:
        v = v.unsqueeze(0).unsqueeze(0)
    return v.to(dtype=model_dtype, device=device)


def _build_loc_prompt(tokenizer, sentences, answer_labels=None):
    """Return (formatted_prompt, sentence_token_ranges, encoding_no_offset)."""
    messages = get_localization_messages(sentences, N_SENTENCES, answer_labels)
    fmt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    fmt = _strip_eot(fmt)
    if not fmt.endswith(" "):
        fmt += " "

    enc_off = tokenizer(
        fmt, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True
    )
    offset_map = enc_off["offset_mapping"][0]
    enc = {k: v for k, v in enc_off.items() if k != "offset_mapping"}

    ranges = []
    for i, s in enumerate(sentences):
        marker = f"SENTENCE {i+1}: {s}"
        sc = fmt.find(marker)
        if sc == -1:
            ranges.append((0, 0))
            continue
        ec = sc + len(marker)
        ts = te = None
        for ti, (cs, ce) in enumerate(offset_map.tolist()):
            if ts is None and ce > sc:
                ts = ti
            if cs < ec:
                te = ti + 1
        ranges.append((ts or 0, te or 0))

    return fmt, ranges, enc


def _make_loc_hook(t_start, t_end, vector, coeff):
    def hook_fn(module, input, output):
        hs = output[0] if isinstance(output, tuple) else output
        steer = vector.to(device=hs.device, dtype=hs.dtype).detach()
        B, T, D = hs.shape
        s, e = max(0, t_start), min(t_end, T)
        if s >= e:
            return output
        delta = coeff * steer.expand(B, e - s, -1)
        hs = hs.clone()
        hs[:, s:e, :] = hs[:, s:e, :] + delta
        return (hs,) + output[1:] if isinstance(output, tuple) else hs
    return hook_fn


@torch.inference_mode()
def eval_localization(model, tokenizer, eval_concepts, n_trials=10, device=None, verbose=False, vec_dir=None, rng=None, answer_scheme="numeric", eval_layers=None):
    """
    Sentence localization accuracy averaged over eval_concepts × layers × coeffs.
    Returns dict with 'mean_accuracy' and breakdown by layer/coeff.
    """
    if device is None:
        device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    decoder_layers = get_decoder_layers(model)
    _vec_dir = Path(vec_dir) if vec_dir else DEFAULT_VEC_DIR
    eval_layers = list(eval_layers) if eval_layers is not None else _get_eval_layers(_vec_dir)
    _rng = rng if rng is not None else random

    answer_labels, answer_token_ids = _answer_labels_and_tokens(tokenizer, answer_scheme)
    prompt_labels = None if answer_scheme == "numeric" else answer_labels

    results = defaultdict(list)  # (layer, coeff) -> list of bool

    model.eval()
    for concept in eval_concepts:
        for layer in eval_layers:
            for coeff in EVAL_COEFFS:
                vector = _load_vector(concept, layer, model_dtype, device, vec_dir=_vec_dir)
                if vector is None:
                    continue

                for _ in range(n_trials):
                    sentences = _rng.sample(LOCALIZATION_SENTENCES, N_SENTENCES)
                    inject_pos = _rng.randint(0, N_SENTENCES - 1)
                    _, ranges, enc = _build_loc_prompt(tokenizer, sentences, prompt_labels)
                    enc = {k: v.to(device) for k, v in enc.items()}

                    t_s, t_e = ranges[inject_pos]
                    if t_s == t_e:
                        continue

                    handle = decoder_layers[layer].register_forward_hook(
                        _make_loc_hook(t_s, t_e, vector, coeff)
                    )
                    out = model(**enc)
                    handle.remove()

                    logits = out.logits[0, -1, :]
                    answer_logits = torch.stack([logits[token] for token in answer_token_ids])
                    pred = answer_logits.argmax().item()
                    results[(layer, coeff)].append(int(pred == inject_pos))

    if not results:
        return {"mean_accuracy": float("nan"), "std_accuracy": float("nan"),
                "by_layer_coeff": {}, "by_layer": {}, "by_coeff": {}}

    all_hits = []   # every individual trial outcome (0 or 1)
    by_lc    = {}
    by_layer = {}   # layer -> list of per-cell means
    by_coeff = {}   # coeff -> list of per-cell means

    for (layer, coeff), hits in results.items():
        all_hits.extend(hits)
        acc = float(np.mean(hits))
        by_lc[f"L{layer}_c{coeff}"] = acc
        by_layer.setdefault(layer, []).append(acc)
        by_coeff.setdefault(coeff, []).append(acc)

    by_layer_mean = {f"L{l}": float(np.mean(v)) for l, v in by_layer.items()}
    by_coeff_mean = {f"c{c}": float(np.mean(v)) for c, v in by_coeff.items()}

    if verbose:
        print("    per (layer, coeff):")
        for k, v in sorted(by_lc.items()):
            print(f"      {k}: {v:.3f}")
        print("    per layer (avg over coeffs):")
        for k, v in sorted(by_layer_mean.items()):
            print(f"      {k}: {v:.3f}")
        print("    per coeff (avg over layers):")
        for k, v in sorted(by_coeff_mean.items()):
            print(f"      {k}: {v:.3f}")

    return {
        "mean_accuracy": float(np.mean(all_hits)),
        "std_accuracy":  float(np.std(all_hits)),
        "by_layer_coeff": by_lc,
        "by_layer":       by_layer_mean,
        "by_coeff":       by_coeff_mean,
    }


@torch.inference_mode()
def eval_strength_comparison(model, tokenizer, eval_concepts, n_trials=10, device=None, verbose=False, vec_dir=None, rng=None, eval_layers=None):
    """
    Strength comparison accuracy averaged over eval_concepts × layers × strength_pairs.
    Returns dict with 'mean_accuracy' and breakdown.
    """
    if device is None:
        device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    decoder_layers = get_decoder_layers(model)
    _vec_dir = Path(vec_dir) if vec_dir else DEFAULT_VEC_DIR
    eval_layers = list(eval_layers) if eval_layers is not None else _get_eval_layers(_vec_dir)
    _rng = rng if rng is not None else random

    token_1 = tokenizer.encode("1", add_special_tokens=False)[-1]
    token_2 = tokenizer.encode("2", add_special_tokens=False)[-1]

    results = defaultdict(list)  # (layer, pair) -> list of bool

    model.eval()
    for concept in eval_concepts:
        for layer in eval_layers:
            vector = _load_vector(concept, layer, model_dtype, device, vec_dir=_vec_dir)
            if vector is None:
                continue

            for (weak, strong) in STRENGTH_PAIRS:
                for _ in range(n_trials):
                    sentences = _rng.sample(LOCALIZATION_SENTENCES, 2)
                    _, sent_ranges, enc = build_strength_comparison_prompt(tokenizer, sentences)
                    enc = {k: v.to(device) for k, v in enc.items()}
                    r1, r2 = sent_ranges[0], sent_ranges[1]
                    if r1[0] == r1[1] or r2[0] == r2[1]:
                        continue

                    # Trial A: strong at sentence 1 → expect token_1
                    handle = decoder_layers[layer].register_forward_hook(
                        make_dual_injection_hook(r1, r2, vector, strong, weak, device)
                    )
                    out = model(**enc)
                    handle.remove()
                    ld_A = (out.logits[0, -1, token_1] - out.logits[0, -1, token_2]).item()

                    # Trial B: strong at sentence 2 → expect token_2
                    handle = decoder_layers[layer].register_forward_hook(
                        make_dual_injection_hook(r1, r2, vector, weak, strong, device)
                    )
                    out = model(**enc)
                    handle.remove()
                    ld_B = (out.logits[0, -1, token_1] - out.logits[0, -1, token_2]).item()

                    correct = int(ld_A > 0) + int(ld_B < 0)
                    results[(layer, (weak, strong))].append(correct / 2)

    if not results:
        return {"mean_accuracy": float("nan"), "std_accuracy": float("nan"),
                "by_layer_pair": {}, "by_layer": {}, "by_pair": {}}

    all_hits = []   # every individual trial outcome (0, 0.5, or 1)
    by_lp    = {}
    by_layer = {}
    by_pair  = {}

    for (layer, pair), vals in results.items():
        all_hits.extend(vals)
        acc = float(np.mean(vals))
        by_lp[f"L{layer}_({pair[0]},{pair[1]})"] = acc
        by_layer.setdefault(layer, []).append(acc)
        by_pair.setdefault(pair,  []).append(acc)

    by_layer_mean = {f"L{l}":              float(np.mean(v)) for l, v in by_layer.items()}
    by_pair_mean  = {f"({p[0]},{p[1]})":   float(np.mean(v)) for p, v in by_pair.items()}

    if verbose:
        print("    per (layer, pair):")
        for k, v in sorted(by_lp.items()):
            print(f"      {k}: {v:.3f}")
        print("    per layer (avg over pairs):")
        for k, v in sorted(by_layer_mean.items()):
            print(f"      {k}: {v:.3f}")
        print("    per pair (avg over layers):")
        for k, v in sorted(by_pair_mean.items()):
            print(f"      {k}: {v:.3f}")

    return {
        "mean_accuracy": float(np.mean(all_hits)),
        "std_accuracy":  float(np.std(all_hits)),
        "by_layer_pair": by_lp,
        "by_layer":      by_layer_mean,
        "by_pair":       by_pair_mean,
    }


if __name__ == "__main__":
    import argparse, json
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--adapter", default=None, help="Path to PEFT adapter dir")
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--n_trials", type=int, default=10)
    parser.add_argument("--answer_scheme", choices=["numeric", "letters"], default="numeric")
    args = parser.parse_args()

    split = json.loads(Path(args.split_file).read_text())
    eval_concepts = split["eval"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    print("=== Localization ===")
    loc = eval_localization(model, tokenizer, eval_concepts, n_trials=args.n_trials, verbose=True, answer_scheme=args.answer_scheme)
    print(f"Mean: {loc['mean_accuracy']:.4f}")

    print("\n=== Strength Comparison ===")
    sc = eval_strength_comparison(model, tokenizer, eval_concepts, n_trials=args.n_trials, verbose=True)
    print(f"Mean: {sc['mean_accuracy']:.4f}")
