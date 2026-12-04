from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from .common import ADAPTERS, MODEL, ROOT, STUDY, load_yaml, verified_adapter_hashes, write_json
from .inference import load_model, model_context, study_identity

VENDOR = ROOT / "ift_reproduction/vendor/IFT-introspection-2092"
LOCALIZATION_LAYERS = (0, 3, 6, 9, 12, 15)
REPORTED = {"base": 0.0942, "ift": 0.6723, "control": 0.1024}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=STUDY / "configs/study.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    hashes = verified_adapter_hashes()
    concepts = json.loads((VENDOR / "train-SFT/concept_split.json").read_text())["eval"]
    missing = [
        f"{concept}_{layer}_last.pt" for concept in concepts for layer in LOCALIZATION_LAYERS
        if not (args.vectors / f"{concept}_{layer}_last.pt").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} held-out localization vectors; first is {missing[0]}")
    manifest = json.loads((args.vectors / "generation_manifest.json").read_text())
    if manifest["model"] != MODEL["model_id"] or manifest["revision"] != MODEL["revision"]:
        raise ValueError("Localization vectors use another model or revision")

    model, tokenizer = load_model(args.device, args.cache_dir, args.online)
    sys.path.insert(0, str(VENDOR / "train-SFT"))
    from eval_introspection import eval_localization
    from train import eval_visible_marker_control, get_decoder_layers

    results = {}
    configuration = load_yaml(args.config)
    started = time.monotonic()
    seed = configuration["seed"]
    for arm in ADAPTERS:
        with model_context(model, arm):
            results[arm] = eval_localization(
                model, tokenizer, concepts, n_trials=10, device=args.device,
                vec_dir=args.vectors, rng=random.Random(seed), eval_layers=LOCALIZATION_LAYERS,
            )
        print(arm, results[arm]["mean_accuracy"], flush=True)
    with model_context(model, "control"):
        marker = eval_visible_marker_control(
            model, tokenizer, get_decoder_layers(model), concepts, 10, args.device,
            next(model.parameters()).dtype, args.vectors, LOCALIZATION_LAYERS, seed,
        )
    print("control visible-marker code", marker["mean_accuracy"], flush=True)
    tolerance = configuration["gates"]["localization_tolerance"]
    passed = all(abs(results[arm]["mean_accuracy"] - target) <= tolerance for arm, target in REPORTED.items())
    passed = passed and abs(marker["mean_accuracy"] - 0.994) <= tolerance
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "stage": "localization", "passed": passed, "identity": study_identity(args.config),
        "model": MODEL, "adapter_hashes": hashes, "dtype": str(next(model.parameters()).dtype),
        "reference": REPORTED, "tolerance": tolerance, "results": results,
        "visible_marker_control": marker, "visible_marker_reference": 0.994,
        "concepts": len(concepts), "trials_per_cell": 10, "seed": seed,
        "elapsed_seconds": time.monotonic() - started,
    })
    if not passed:
        raise SystemExit("Localization did not reproduce within the preregistered tolerance")


if __name__ == "__main__":
    main()
