from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import torch
import os
import sys
import argparse
import numpy as np
from pathlib import Path

def get_model_type(tokenizer):
    """Detect model type from tokenizer (llama, qwen, or gemma)"""
    model_name = tokenizer.name_or_path.lower()
    if "qwen" in model_name:
        return "qwen"
    elif "gemma" in model_name:
        return "gemma"
    else:
        return "llama"

def get_model_short_name(tokenizer_or_model_name):
    """Short model name used for saved_vectors directory layout."""
    name = (tokenizer_or_model_name.name_or_path.lower()
            if hasattr(tokenizer_or_model_name, 'name_or_path')
            else str(tokenizer_or_model_name).lower())
    if "qwen" in name:
        return "qwen"
    # Gemma 4 variants — check before generic "gemma"
    if "gemma-4" in name or "gemma4" in name:
        if "26b" in name or "27b" in name:
            return "gemma4_26b"
        if "e4b" in name or "-4b" in name:
            return "gemma4_e4b"
        if "e2b" in name or "-2b" in name:
            return "gemma4_e2b"
        return "gemma4"
    if "gemma" in name:
        return "gemma"
    # Llama family — distinguish small models from 8B (backward compat)
    if "-1b" in name or "_1b-" in name or "llama-3.2-1b" in name:
        return "llama_1b"
    if "-3b" in name or "_3b-" in name or "llama-3.2-3b" in name:
        return "llama_3b"
    return "llama"  # Llama 8B and any others

def format_prompt(model_type_or_tokenizer, user_message, dataset_name=None):
    """Format prompt for steering vector computation.

    Uses tokenizer.apply_chat_template when a tokenizer is passed (preferred,
    works uniformly for llama/qwen/gemma). Falls back to hand-rolled templates
    when a model_type string is passed (legacy path).
    """
    if dataset_name == "simple_data":
        msg = f"Tell me about {user_message}."
    else:
        msg = user_message

    if hasattr(model_type_or_tokenizer, 'apply_chat_template'):
        tokenizer = model_type_or_tokenizer
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    model_type = model_type_or_tokenizer
    if model_type == "qwen":
        return f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n"
    elif model_type == "gemma":
        return f"<start_of_turn>user\n{msg}<end_of_turn>\n<start_of_turn>model\n"
    else:  # llama
        return f"<|start_header_id|>user<|end_header_id|>{msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"

def get_data(dataset_name):
    """Load raw data from data/dataset/{name}.json (project-root relative)."""
    # Walk up from this file to the project root: code/utils/ -> code/ -> project root
    project_root = Path(__file__).resolve().parent.parent.parent
    dataset_dir = project_root / "data" / "dataset"

    if dataset_name == "simple_data":
        with open(dataset_dir / "simple_data.json", "r") as f:
            data = json.load(f)
        return data
    elif dataset_name == "complex_data":
        with open(dataset_dir / "complex_data.json", "r") as f:
            data = json.load(f)
        return data
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name!r}")


def compute_vector_single_prompt(model, tokenizer, dataset_name, steering_prompt, layer_idx):
    """
    Compute last-token activation vector for a single prompt/sentence.
    Returns the hidden state at the final prompt token (last-token representation).
    """
    prompt = format_prompt(tokenizer, steering_prompt, dataset_name)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        prompt_last_vector = outputs.hidden_states[layer_idx][:, prompt_len - 1, :].detach().cpu()
        del outputs
    return prompt_last_vector

def compute_concept_vector(model, tokenizer, dataset_name, layer_idx):
    """
    Compute last-token steering vectors for all concepts in the dataset.

    Returns:
        dict: {concept_name: vec_last}  (1-D tensor, shape [hidden_dim])

    Method:
        simple_data:  vector(word) - mean(vector(baseline_words))
        complex_data: mean(last-token activations over pos_sentences)
                      - mean(last-token activations over neg_sentences)
    """
    data = get_data(dataset_name)
    steering_vectors = {}

    if dataset_name == "simple_data":
        concept_words = data["concept_vector_words"]
        baseline_words = data["baseline_words"][:50]

        print(f"Computing baseline mean from {len(baseline_words)} words...")
        baseline_vecs = []
        for word in tqdm(baseline_words, desc="Baseline vectors", mininterval=0, file=sys.stderr):
            vec = compute_vector_single_prompt(model, tokenizer, dataset_name, word, layer_idx)
            baseline_vecs.append(vec)
        baseline_mean = torch.stack(baseline_vecs, dim=0).mean(dim=0).squeeze()

        for word in tqdm(concept_words, desc="Concept vectors", mininterval=0, file=sys.stderr):
            vec = compute_vector_single_prompt(model, tokenizer, dataset_name, word, layer_idx)
            steering_vectors[word] = vec.squeeze() - baseline_mean

    elif dataset_name == "complex_data":
        print(f"data keys: {list(data.keys())[:5]} ... ({len(data)} total)")
        for concept_name in data.keys():
            pos_sentences = data[concept_name][0]
            neg_sentences = data[concept_name][1]
            print(f"\nProcessing {concept_name}: {len(pos_sentences)} pos, {len(neg_sentences)} neg")

            pos_vecs = [compute_vector_single_prompt(model, tokenizer, dataset_name, s, layer_idx)
                        for s in tqdm(pos_sentences, desc=f"{concept_name} (pos)", mininterval=0, file=sys.stderr)]
            neg_vecs = [compute_vector_single_prompt(model, tokenizer, dataset_name, s, layer_idx)
                        for s in tqdm(neg_sentences, desc=f"{concept_name} (neg)", mininterval=0, file=sys.stderr)]

            pos_mean = torch.stack(pos_vecs, dim=0).mean(dim=0).squeeze()
            neg_mean = torch.stack(neg_vecs, dim=0).mean(dim=0).squeeze()
            steering_vectors[concept_name] = pos_mean - neg_mean

    print(f"\nComputed {len(steering_vectors)} last-token steering vectors")
    return steering_vectors
        
        
    
# sweep every 4 layers for now
def sweep_layers(model, tokenizer, dataset_name, layer_indices=[i for i in range(32) if i % 4 == 0], save_dir="concept_vectors"):
    """
    Sweep through all layers and compute steering vectors for each layer
    
    Args:
        model: the model to use
        tokenizer: the tokenizer to use
        dataset_name: "simple_data" or "complex_data"
        layer_indices: list of layer indices to compute steering vectors for
        save_dir: base directory to save vectors (default: "concept_vectors")
        
    Returns:
        dict: {layer_idx: {concept_name: [prompt_last_vec_numpy, prompt_avg_vec_numpy]}}
    """
    all_steering_vectors = {}   
    for layer_idx in layer_indices:
        print(f"\n{'='*60}")
        print(f"PROCESSING LAYER {layer_idx}")
        print(f"{'='*60}")
        
        # Get dictionary of concept vectors for this layer
        concept_vecs = compute_concept_vector(model, tokenizer, dataset_name, layer_idx)
        
        # Save vectors to disk (last-token only)
        for concept_name, vec_last in concept_vecs.items():
            concept_dir = Path(save_dir) / concept_name
            concept_dir.mkdir(parents=True, exist_ok=True)
            torch.save(vec_last, concept_dir / f"layer_{layer_idx}_prompt_last.pt")

        all_steering_vectors[layer_idx] = {
            concept: vec.numpy()
            for concept, vec in concept_vecs.items()
        }
    
    return all_steering_vectors