# Introspection Fine-Tuning (IFT): Training Small LLMs to Introspect

**TLDR:** Small LLMs (1B–8B) can be trained to detect and localize perturbations to their own internal activations via supervised fine-tuning on self-generated steering-vector examples, boosting a 1B model's introspection accuracy from chance-level to 60% while preserving general capabilities.

---

## Overview

Can language models tell when their internal representations have been tampered with? We study this by injecting concept-representing steering vectors into a model's residual stream and asking the model to report what happened.

**Contributions:**

1. **Confound diagnosis.** The binary yes/no detection paradigm is confounded in small models: steering inflates affirmative logits uniformly regardless of question content (r = 0.999 with a factual-no control).
2. **Two confound-free metrics.** *Sentence localization* — identify which of N sentences was perturbed (chance = 1/N) — and *strength comparison* — identify which of two sentences received a stronger injection (chance = 50%).
3. **Scale study.** Introspection emerges reliably at 2–3B parameters and generally increases with scale. Llama-1B performs at or below chance; Llama-8B peaks at ~88% localization.
4. **Introspection Fine-Tuning (IFT).** Supervised fine-tuning on sentence-localization examples from the model's own perturbed forward passes raises Llama-1B localization from 9.6% → 60.6% (6×), generalizing zero-shot to strength comparison (30.2% → 52.2%).

---

## Repository Structure

```
├── code/
│   ├── experiments/
│   │   ├── main.py                          # Sentence localization + binary detection
│   │   ├── strength_comparison.py           # Strength comparison experiment
│   │   ├── position_detection.py            # Binary detection (yes/no confound study)
│   │   ├── mechinterp.py                    # Mechanistic interpretability experiments
│   │   └── mechinterp_patching.py           # Activation patching experiments
│   ├── utils/
│   │   ├── all_prompts.py                   # All prompt templates
│   │   ├── compute_concept_vector_utils.py  # Steering vector computation
│   │   ├── save_vectors.py                  # Vector extraction and saving
│   │   ├── inject_concept_vector.py         # Forward-hook injection utilities
│   │   └── api_utils.py                     # GPT-4.1-mini API calls (concept generation)
│   └── analysis/
│       ├── analyze_detection_control.py
│       ├── compute_position_detection_accuracy.py
│       └── plot_strength_comparison_adjusted.py
├── train-SFT/
│   ├── train.py                             # IFT training script (LoRA fine-tuning)
│   ├── eval_introspection.py                # IFT evaluation (localization + strength)
│   └── concept_split.json                   # Train/eval concept split (950/50)
├── data/
│   ├── dataset/
│   │   ├── simple_data.json                 # 500 concrete noun concepts
│   │   └── complex_data.json                # 500 abstract contrastive concept pairs
│   └── saved_vectors/                       # Pre-computed steering vectors
├── scripts/
│   └── generate_concepts.py                 # GPT-4.1-mini concept generation script
└── slurm/                                   # SLURM job scripts for cluster
```

---

## Setup

```bash
pip install torch transformers peft accelerate tqdm numpy
```

For concept generation (datasets are already provided; this is optional):

```bash
export OPENAI_API_KEY=your_key_here
pip install openai
```

Python 3.10+ and PyTorch 2.1+ recommended. All experiments were run on NVIDIA H100 GPUs.

---

## Datasets

**Simple Dataset:** 500 concrete nouns (e.g., Aardvarks, Glaciers, Trumpets). Steering vector = h(concept word) − mean(h(50 baseline words)).

**Complex Dataset:** 500 abstract contrastive pairs (e.g., deterministic\_vs\_probabilistic\_algorithms, cooperation\_vs\_competition). Steering vector = mean(h(positive sentences)) − mean(h(foil sentences)).

Both datasets are in `data/dataset/`.

To recompute vectors for a new model:

```bash
python code/utils/save_vectors.py \
    --model_id meta-llama/Llama-3.2-1B-Instruct \
    --dataset simple \
    --output_dir data/saved_vectors/llama_1b
```

---

## Evaluation Experiments

**Binary Detection (confound study):**

```bash
python code/experiments/position_detection.py \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --layers 0 4 8 12 16 20 24 30 \
    --coeffs 1 2 3 4 5
```

**Sentence Localization:**

```bash
python code/experiments/main.py \
    --model_id meta-llama/Llama-3.2-3B-Instruct \
    --vec_dir data/saved_vectors/llama_3b \
    --task localization \
    --n_sentences 10 \
    --layers 0 3 6 9 12 15 18 21 24 27 30 \
    --coeffs 1 2 5 10 50 250
```

**Strength Comparison:**

```bash
python code/experiments/strength_comparison.py \
    --model_id meta-llama/Llama-3.2-3B-Instruct \
    --vec_dir data/saved_vectors/llama_3b \
    --pairs "(1,5)" "(2,10)" "(10,50)" \
    --layers 0 3 6 9 12 15 18 21 24 27 30
```

---

## Introspection Fine-Tuning (IFT)

IFT fine-tunes a model on sentence-localization examples constructed from its own perturbed forward passes. Six conditions cross two axes: **layer mode** (Fixed: always layer 3; Random: sample uniformly) × **vector type** (Gaussian noise; Semantic concept vector; Semantic+Reasoning).

### Training

```bash
python train-SFT/train.py \
    --model_id meta-llama/Llama-3.2-1B-Instruct \
    --vec_dir data/saved_vectors/llama_1b \
    --split_file train-SFT/concept_split.json \
    --output_dir train-SFT/results/llama_1b_random_semantic \
    --layer_mode random \
    --injection semantic \
    --epochs 3 \
    --concepts_per_epoch 100 \
    --n_trials 10
```

| Argument | Options | Description |
|---|---|---|
| `--layer_mode` | `fixed`, `random` | Fixed = always layer 3; Random = uniform from {0,3,6,9,12,15} |
| `--injection` | `gaussian`, `semantic`, `semantic_reasoning` | Vector type used during training |
| `--epochs` | int | Number of training epochs (3 in paper) |
| `--concepts_per_epoch` | int | Concepts sampled per epoch (100 in paper) |

Training configuration: LoRA r=16, α=32, dropout=0.05 on all attention + MLP projections; AdamW lr=2×10⁻⁴, weight decay 0.01, gradient accumulation 8 steps, linear warmup 50 steps, bfloat16.

### Evaluation

```bash
python train-SFT/eval_introspection.py \
    --model_id meta-llama/Llama-3.2-1B-Instruct \
    --adapter_dir train-SFT/results/llama_1b_random_semantic/epoch_02 \
    --vec_dir data/saved_vectors/llama_1b \
    --split_file train-SFT/concept_split.json \
    --eval_coeffs 1 2 5 10 \
    --strength_pairs "(1,5)" "(2,10)" "(10,50)"
```

Reports mean accuracy over all (layer, coefficient) cells for localization and (layer, pair) cells for strength comparison. Chance = 10% localization, 50% strength comparison.

---

## Key Results

### Scale Study (no fine-tuning)

| Model | Avg Loc% | Avg Str% |
|---|---|---|
| Llama-1B | 9.6 (chance) | 30.2 (below chance) |
| Llama-3B | 14.4 | 41.6 |
| Llama-8B | 16.8 | 44.1 |
| Gemma-2B | above chance | above chance |
| Gemma-4B | above chance | above chance |
| Gemma-26B | above chance | above chance |

Peak accuracy (best layer × coefficient) reaches ~65% localization for Llama-3B and ~88% for Llama-8B.

### IFT Results (Random-Layer Conditions)

| Model | Condition | Avg Loc% | Avg Str% |
|---|---|---|---|
| Llama-1B | Baseline (pre-IFT) | 9.6 | 30.2 |
| | Random · Gaussian | 14.9 | 37.6 |
| | Random · Semantic | **60.6** | 47.8 |
| | Random · Sem+Rsn | 55.5 | **52.2** |
| Llama-3B | Baseline | 14.4 | 41.6 |
| | Random · Semantic | **34.7** | **42.5** |
| Llama-8B | Baseline | 16.8 | 44.1 |
| | Random · Semantic | **28.3** | 48.1 |
| | Random · Sem+Rsn | 21.4 | **44.9** |

### General Capabilities (preserved after IFT)

| Model | Condition | MMLU% | Winogrande% |
|---|---|---|---|
| Llama-1B | Baseline | 49.1 | 60.4 |
| | Random · Semantic | 46.7 | 60.6 |
| | Random · Sem+Rsn | 48.1 | 60.4 |
| Llama-8B | Baseline | 69.6 | 73.8 |
| | Random · Semantic | 67.7 | 74.0 |
| | Random · Sem+Rsn | 68.6 | 76.4 |

---

## Concept Generation (Optional)

Datasets are already provided. To regenerate:

```bash
export OPENAI_API_KEY=your_key_here
python scripts/generate_concepts.py --type simple --n 500 --output data/dataset/simple_data.json
python scripts/generate_concepts.py --type complex --n 500 --output data/dataset/complex_data.json
```

---

## SLURM Scripts

Scripts are in `slurm/` and `train-SFT/slurm/`. Before use:

1. Edit `slurm/env_conda_gemma4cl.sh` — set `CONDA_ENV` to your conda environment path.
2. Update `--account` and `--partition` in each job script to match your cluster.
3. Submit from the repo root: `sbatch train-SFT/slurm/sft_small_random_sem.sh`

---

## Notes

- **Gemma-4 IFT:** LoRA fine-tuning of Gemma-4 models is currently blocked by a `Gemma4ClippableLinear` layer incompatibility with PEFT. Gemma-4 results are zero-shot evaluation only.
- **GSM8K:** All models score near 0% on GSM8K under lm-evaluation-harness default zero-shot prompts, consistent with known format sensitivity of instruct-tuned models under this setup.
- **API keys:** All keys are read from environment variables; nothing is hardcoded.

---

## Citation

```
@article{anonymous2025ift,
  title={Introspection Fine-Tuning (IFT): Training Small LLMs to Introspect},
  author={Anonymous},
  year={2025}
}
```
