from compute_concept_vector_utils import compute_concept_vector, get_model_short_name
from inject_concept_vector import inject_concept_vector
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import argparse
import json
import numpy as np
from pathlib import Path


def log_dataset_counts(project_root: Path, datasets: list[str]) -> None:
    """Print how many concepts are in each JSON — vectors sweep all of them (whatever generate_concepts wrote)."""
    ddir = project_root / "data" / "dataset"
    for name in datasets:
        path = ddir / f"{name}.json"
        if not path.is_file():
            print(f"WARN: dataset file missing (run generate_concepts first): {path}")
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if name == "simple_data":
            n = len(data.get("concept_vector_words", []))
            print(f"Dataset {name}: {n} concept words → vectors computed for ALL of these")
        elif name == "complex_data":
            n = len(data)
            print(f"Dataset {name}: {n} contrastive concepts → vectors computed for ALL of these")


def _dataset_concepts(project_root: Path, dataset_name: str) -> list[str]:
    dataset_dir = project_root / "data" / "dataset"
    with open(dataset_dir / f"{dataset_name}.json", encoding="utf-8") as f:
        data = json.load(f)
    if dataset_name == "simple_data":
        return list(data["concept_vector_words"])
    if dataset_name == "complex_data":
        return list(data.keys())
    raise ValueError(f"Unknown dataset_name: {dataset_name!r}")


def _vector_path(save_path: Path, concept_name: str, layer_idx: int) -> Path:
    return save_path / f"{concept_name}_{layer_idx}_last.pt"


def sweep_all_layers_and_coefficients(model, tokenizer, model_name, datasets, layer_range, save_dir, project_root):
    """Sweep all layers to compute concept vectors for all concepts in all datasets"""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    for dataset_name in datasets:
        for layer_idx in layer_range:
            expected_concepts = _dataset_concepts(project_root, dataset_name)
            missing = [
                concept_name for concept_name in expected_concepts
                if not _vector_path(save_path, concept_name, layer_idx).exists()
            ]
            if not missing:
                print(f"Skipping {dataset_name} layer {layer_idx}: all {len(expected_concepts)} vectors already exist", flush=True)
                continue

            print(
                f"Computing {dataset_name} layer {layer_idx}: "
                f"{len(missing)}/{len(expected_concepts)} vectors missing",
                flush=True,
            )
            steering_vectors = compute_concept_vector(model, tokenizer, dataset_name, layer_idx)
            for concept_name, vec_last in steering_vectors.items():
                if concept_name not in missing:
                    continue
                torch.save({
                    'vector': vec_last,
                    'model_name': model_name,
                    'concept_name': concept_name,
                    'layer': layer_idx,
                    'vec_type': 'last',
                }, _vector_path(save_path, concept_name, layer_idx))

def main():
    parser = argparse.ArgumentParser(description="Sweep layers and coefficients for concept vector injection")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct",
                       help="Model name or path")
    parser.add_argument("--datasets", type=str, nargs="+",
                       default=["simple_data", "complex_data"],
                       help="Datasets to process")
    parser.add_argument("--layer_range", type=int, nargs="*", default=None,
                       help="Layer indices to sweep (default: all layers from model.config.num_hidden_layers)")
    parser.add_argument("--save_dir", type=str, default=None,
                       help="Directory to save vectors (default: data/saved_vectors/{model_short_name})")

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent
    log_dataset_counts(project_root, list(args.datasets))
    print("Note: vectors use the FULL current JSON catalogs (typically post-generate_concepts); eval jobs may cap concepts separately.", flush=True)

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    short = get_model_short_name(tokenizer)
    if args.save_dir is None:
        args.save_dir = str(project_root / "data" / "saved_vectors" / short)
    if args.layer_range is None or len(args.layer_range) == 0:
        cfg = model.config
        n_layers = (
            getattr(cfg, 'num_hidden_layers', None)
            or getattr(cfg, 'num_layers', None)
            or getattr(cfg, 'n_layers', None)
            or getattr(cfg, 'num_decoder_layers', None)
            or getattr(getattr(cfg, 'text_config', None), 'num_hidden_layers', None)
        )
        if n_layers is None:
            # Last resort: count transformer blocks directly from the model
            inner = getattr(model, 'model', model)
            layers_attr = getattr(inner, 'layers', None) or getattr(inner, 'blocks', None)
            if layers_attr is not None:
                n_layers = len(layers_attr)
        if n_layers is None:
            raise AttributeError(
                f"{type(cfg).__name__} has no recognisable layer-count attribute. "
                f"Config keys: {sorted(cfg.to_dict().keys())}"
            )
        args.layer_range = list(range(0, n_layers, 3))  # every 3rd layer
        print(f"Layer range from model config: every 3rd of 0..{n_layers-1} → {args.layer_range}")
    else:
        print(f"Layer range from CLI: {args.layer_range}")
    print(f"Save dir: {args.save_dir}")

    sweep_all_layers_and_coefficients(
        model, tokenizer, args.model, args.datasets, args.layer_range, args.save_dir, project_root
    )

if __name__ == "__main__":
    main()
