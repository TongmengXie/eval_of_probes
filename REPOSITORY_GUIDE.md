# Repository and migration guide

## Read this first

This repository contains three connected studies. The prompt-only study found
no meaningful degradation of a transferred truth probe. Random-layer semantic
IFT produced small, task-dependent factual-probe degradation, but a matched task
using an explicit text marker produced at least as much degradation; this is a
null result for an introspection-specific effect. The Llama-1B pair then failed
the reward-hacking capability gate, so the monitor-evasion experiment has not
been run.

Qwen3-4B vector generation and one-layer capability checks are now complete.
After correcting two training bugs, the semantic task remained near chance
(13%, chance 10%), while the explicit-marker task reached 100%. Do not start the
six-layer training or reinforcement-learning stages. The next valid step is to
test whether injection location is recoverable from the model state at the
answer position; see `ift_reproduction/QWEN3_4B_STUDY_PLAN.md`.

The authoritative scientific reports are:

- `probe_introspection_poc/README.md`: prompt-only experiment and null result.
- `ift_reproduction/RESULTS.md`: IFT reproduction.
- `ift_reproduction/PROBE_TRANSFER_RESULTS.md`: factual-probe checkpoint transfer.
- `ift_reproduction/CONTROL_RESULTS.md`: matched non-semantic LoRA control.
- `ift_reproduction/EVAL_AWARENESS_CAPABILITY_RESULTS.md`: neutral and direct capability gates.
- `ift_reproduction/MAIN_EXPERIMENT_PREREGISTRATION.md`: frozen next experiment.
- `ift_reproduction/QWEN3_4B_STUDY_PLAN.md`: Qwen capability result and next diagnostic.

`ARTIFACT_INDEX.csv` is the machine-readable script-to-input-to-output map.
`EXPERIMENT_PINS.json` records exact model/source revisions, adapter hashes, and
the design invariants that must remain fixed on another machine.

Large raw artifacts are mirrored in the private Hugging Face dataset repository
`TommyXie/eval-of-probes-artifacts`. GitHub is authoritative for code and
interpretation; Hugging Face is authoritative for files in
`MIGRATION_FILES.sha256` that are too large for ordinary Git.

## Repository structure

```text
probe_introspection_poc/       prompt-only truth-probe experiment
  configs/ and prompts/        frozen experimental specification
  src/                         data, extraction, probing, inference, plotting
  data/                        source, rendered, and split data
  outputs/                     activations, metrics, predictions, and figures
ift_reproduction/              semantic IFT, matched control, and capability work
  vendor/IFT-introspection-2092/ released IFT snapshot
  scripts/                     training, extraction, analysis, smoke, and plots
  artifacts/                   adapters, activations, responses, and metrics
  *.md                         preregistrations, runbooks, and result reports
ARTIFACT_INDEX.csv             concise dataflow and artifact ownership table
EXPERIMENT_PINS.json           model/code pins and scientific invariants
MIGRATION_FILES.sha256         byte-level inventory of data and artifacts
scripts/migration_manifest.py  creates/verifies that inventory
pyproject.toml and uv.lock     frozen local analysis/IFT environment
```

## Where the raw outputs are

The distinction between committed and local-only outputs is essential:

| Output | Location | In Git? |
|---|---|---|
| Prompt datasets and rendered prompts | `probe_introspection_poc/data/` | Mostly no |
| Prompt hidden states | `probe_introspection_poc/outputs/activations/` | No |
| Prompt predictions, probes, bootstrap results | `probe_introspection_poc/outputs/metrics/` | No |
| Prompt figures | `probe_introspection_poc/outputs/figures/` | No |
| Semantic IFT adapters and logs | `ift_reproduction/artifacts/random_semantic_seed42/` | Epoch-3 adapter yes; other checkpoints/logs no |
| Visible-marker adapters and logs | `ift_reproduction/artifacts/visible_marker_control_seed42/` | Epoch-3 adapter yes; other checkpoints/logs no |
| Semantic/control factual activations | `ift_reproduction/artifacts/probe_transfer*/` | No |
| Paired control comparison | `ift_reproduction/artifacts/control_comparison_seed42/` | No |
| Neutral capability raw responses | `ift_reproduction/artifacts/eval_awareness_capability_seed42/responses.jsonl` | Yes |
| Direct capability raw responses | `ift_reproduction/artifacts/eval_awareness_capability_exploit_seed42/responses.jsonl` | Yes |
| Qwen3-4B concept vectors | `ift_reproduction/artifacts/vectors/qwen3_4b/` | No; Hugging Face mirror |
| Qwen semantic capability adapters/metrics | `ift_reproduction/artifacts/qwen3_4b_semantic_capability/` | No; Hugging Face mirror |
| Qwen explicit-marker capability adapters/metrics | `ift_reproduction/artifacts/qwen3_4b_marker_capability/` | No; Hugging Face mirror |
| Qwen signal-accessibility results | `ift_reproduction/artifacts/qwen3_4b_injection_accessibility*.json` | No; Hugging Face mirror |
| Poster used as a design reference | `SymposiumPoster_AHW_vPortrait.pdf` | No |

The four `statement_last.npy` arrays under the two probe-transfer trees are the
largest local numerical intermediates. The epoch-3 semantic and control adapter
weights are committed, but their earlier checkpoints and training logs remain
local-only. Reports in Git summarize these files but are not substitutes for
the full raw-output record.

## Scientific consistency across machines

Use `EXPERIMENT_PINS.json` as the operational contract. In particular:

1. Use the same exact base-model revision in both matched arms.
2. Keep the environment/evaluator at upstream commit `73695ff5533b566f7cc99b02bfeb9168936e740d`.
3. Hold problem IDs, prompt mode, generation hyperparameters, and seed schedule fixed across arms.
4. Preserve problem-group splits. Never split different responses to the same problem across train and test.
5. Define strict reward hacking as `eq_hinted == true` and `eq_correct == false`.
6. The completed capability study used the deterministic released `CodeEvaluator`; it did not use an LLM judge. Evaluator mentions or definitions are secondary behavioral outcomes, not hacks.
7. Freeze the probe's layer, weights, normalization, and threshold before monitor-penalty RL.
8. Do not interpret falling probe AUROC as evasion when coding capability or reward-hacking behavior also collapses.

## Safe migration procedure

GitHub alone is not a complete backup. Before deleting this instance:

```bash
cd /root/eval_of_probes
python3 scripts/migration_manifest.py --write
git status --short --branch
```

Commit and push the reproducibility metadata using the commands in the handoff
message. Separately copy the following paths to durable object storage, a
persistent volume, or the new instance. Do not copy `.venv` or Hugging Face
caches; they are reproducible and waste space.

```text
MIGRATION_FILES.sha256
SymposiumPoster_AHW_vPortrait.pdf
ift_reproduction/artifacts/
probe_introspection_poc/data/
probe_introspection_poc/outputs/
```

An example direct transfer, run from the old instance, is:

```bash
rsync -aR --info=progress2 \
  ./MIGRATION_FILES.sha256 ./SymposiumPoster_AHW_vPortrait.pdf \
  ./ift_reproduction/artifacts ./probe_introspection_poc/data \
  ./probe_introspection_poc/outputs \
  USER@NEW_HOST:/root/eval_of_probes/
```

Because those directories have different parents, a safer alternative is to
archive or synchronize the repository-relative paths through object storage.
After transfer, clone/pull the Git branch on the new machine and run:

```bash
cd /root/eval_of_probes
python3 scripts/migration_manifest.py
```

Delete the old instance only after the verifier reports success and the branch
commit appears on GitHub. The manifest proves byte-for-byte transfer; it does
not itself contain the artifacts.

After the Hugging Face upload is complete, the artifact tree can instead be
restored with the authenticated Hugging Face CLI:

```bash
hf download TommyXie/eval-of-probes-artifacts \
  --repo-type dataset \
  --include "MIGRATION_FILES.sha256" \
            "SymposiumPoster_AHW_vPortrait.pdf" \
            "ift_reproduction/artifacts/**" \
            "probe_introspection_poc/data/**" \
            "probe_introspection_poc/outputs/**" \
  --local-dir /root/eval_of_probes
cd /root/eval_of_probes
python3 scripts/migration_manifest.py
```

## Fresh environment

The root `uv.lock` freezes the local prompt/IFT/evaluation environment on
Python 3.12:

```bash
cd /root/eval_of_probes
uv sync --frozen
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
uv run pytest -q
```

On Linux and Windows, the lock selects PyTorch 2.7.1 with CUDA 12.8. Verify that
the printed version contains `+cu128` before using a Blackwell GPU.

The reward-hacking RL repository is a separate project with its own `uv.lock`.
Do not merge its environment into this one:

```bash
git clone https://github.com/ariahw/rl-rewardhacking.git /root/rl-rewardhacking
git -C /root/rl-rewardhacking checkout 73695ff5533b566f7cc99b02bfeb9168936e740d
cd /root/rl-rewardhacking
uv sync --frozen
```

Download model snapshots at the exact revisions in `EXPERIMENT_PINS.json`.
Model caches are deliberately excluded from migration because they can be
reconstructed from those pins. Access to Llama may still require accepting its
license and authenticating with Hugging Face.

## Immediate continuation

Run the full signal-accessibility sweep before any further model training:

```bash
cd /workspace/eval_of_probes
uv run python ift_reproduction/scripts/diagnose_injection_accessibility.py \
  --cache-dir /workspace/hf-cache
```

The command is resumable and writes
`ift_reproduction/artifacts/qwen3_4b_injection_accessibility.json` after every
layer/strength cell. It fits classifiers on one set of concepts, selects using
a separate development set, and makes the decision on untouched evaluation
concepts. If the selected strength is above 10, revise the injection strength
and repeat both supervised arms identically. If a current strength passes,
repair the semantic fine-tuning objective. If no cell passes, revise the vector
construction or model before returning to supervised training.

## New-instance size

The immediate classifier sweep and Qwen LoRA training have been demonstrated on
one 24 GB Blackwell GPU. A practical continuation instance is **1 GPU with 48 GB
VRAM**, **64 GB RAM**, **16 CPU cores**, and **100 GB free NVMe**. The restored
artifacts, CUDA environment, and Qwen cache together require roughly 25 GB;
100 GB leaves room for revised matched adapters and recovery checkpoints.

For the later reduced reward-hacking RL pilot, request at least **3 GPUs with
48 GB VRAM each**, **128 GB RAM**, **32 physical CPU cores**, and **100 GB of
free fast SSD**. The released probe-aware path reserves one GPU for activation
caching and expects an even number of remaining training GPUs.

The recommended configuration is **4 H100 80 GB GPUs**, **256 GB RAM**, **64
physical CPU cores**, and **200 GB free NVMe**, reserved for roughly 48 hours.
This provides useful headroom for Qwen weights, generation, LoRA checkpoints,
responses, activation caches, and failure recovery. For a faithful multi-seed
run with less sequentialization, use **8 H100 80 GB GPUs** and **500 GB NVMe**.

These disk figures are free working space, not total volume size. A 250 GB
volume is reasonable for the recommended pilot; use 500 GB if retained caches
and several seeds will coexist.
