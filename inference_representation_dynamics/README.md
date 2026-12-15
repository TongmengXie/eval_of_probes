# Inference-time compute and factual decodability

## Prospective work

Start with the [agent specification](../docs/decodability/AGENT_SPEC.md)
and the [term registry](../docs/decodability/terms.json). Audit the historical
block selection first. The pilot varied instructions and generation caps.
Worked examples and evaluation cues are separate prospective manipulations.
The pilot failed its expansion criteria. Do not submit the original main job
as the new experiment.

The [original preregistration](PREREGISTRATION.md) and [results](RESULTS.md)
preserve historical labels. The commands below document replay of the original
study. Use new run directories for all revisions.

## Original protocol and execution

The study reconstructs and byte-verifies the original Geometry of Truth splits
from the repository's migration hashes. It uses the original neutral and
introspection paraphrases, and uses the original length-matched factual
instructions for deliberation. Main adds interpretability-informed framing and
an unrelated technical-education control. It audits both matched pairs on the
fully rendered prompt with a four-token tolerance. The shorter neutral wording
serves as the zero-budget training baseline. Each pilot question has five
independent sample seeds per prompt and budget. One seed is assigned to each
paraphrase where a family has five. The same seed schedule is reused across
model arms.

Generation samples up to the requested cap with shared decoding parameters. It
then appends the identical answer delimiter in token space. The delimiter's
last token is the final input to every decoder layer and predicts the first
answer token. The decoder-block residuals are stored as float16 NumPy arrays.
JSONL records index the question and rollout axes, with a manifest mapping the
layer axis. Model answers and labels are stored alongside generated token IDs
and the exact answer token position. Prompt input IDs and delimiter IDs permit
exact replay of the scoring prefix.

Run from the repository root. Create the pinned Python 3.12 environment if
`.venv` is missing:

```bash
study=inference_representation_dynamics
if command -v uv >/dev/null 2>&1; then
  uv_bin=$(command -v uv)
else
  tools="$PWD/$study/artifacts/tools"
  python3.12 -m venv "$tools"
  "$tools/bin/python" -m pip install uv
  uv_bin="$tools/bin/uv"
fi
UV_CACHE_DIR="$PWD/.cache/uv" "$uv_bin" sync --frozen --python "$(command -v python3.12)"
```

The jobs use the interpreter directly. Shell activation is optional. On Viking,
preflight verified the pinned snapshot in this shared scratch cache:

```bash
export IRD_PYTHON="$PWD/.venv/bin/python"
export IRD_HF_CACHE=/mnt/scratch/users/wmd548/myproject/edge_learning/hf_cache/hub
```

On another host with an empty cache, set `IRD_HF_CACHE` to a shared hub cache and
download the pinned snapshot with a licensed Hugging Face account:

```bash
"$PWD/.venv/bin/hf" download meta-llama/Llama-3.2-1B-Instruct \
  --revision 9213176726f574b556790deb65791e0c5aa438b6 \
  --cache-dir "$IRD_HF_CACHE" --exclude 'original/*'
```

The Slurm jobs load the cached revision offline. To restore public inputs on a fresh checkout:

```bash
raw="$PWD/inference_representation_dynamics/artifacts/inputs/raw"
mkdir -p "$raw"
for dataset in cities larger_than; do
  if [[ ! -s "$raw/$dataset.csv" ]]; then
    curl -fsSL "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/main/datasets/$dataset.csv" \
      -o "$raw/$dataset.csv.tmp" &&
      mv "$raw/$dataset.csv.tmp" "$raw/$dataset.csv"
  fi
done
"$IRD_PYTHON" -m inference_representation_dynamics.scripts.preflight --cache-dir "$IRD_HF_CACHE"
```

Preflight verifies the dataset and adapter hashes, prints storage estimates,
and locates the pinned cache. If using trusted prior vectors, export
`IRD_VECTOR_DIR` with the Llama vector directory and its generation manifest.
The localization job otherwise regenerates the 300 held-out vectors with the
existing vector generator. Use the same software and precision across
localization and extraction.

## Slurm

Run on Viking from the repository root with the exported Python and cache
paths above. Request one A40 explicitly when submitting:

```bash
study=inference_representation_dynamics
run_root=$(mktemp -d "$PWD/$study/artifacts/slurm.XXXXXXXX")
job_args=(--parsable --partition=gpu --gres=gpu:1 --output="$run_root/%x-%j.log")
localization_id=$(sbatch "${job_args[@]}" --job-name=ird-localization \
  "$study/scripts/submit.slurm" localization "$run_root") &&
smoke_id=$(sbatch "${job_args[@]}" --job-name=ird-smoke \
  --dependency="afterok:${localization_id%%;*}" --kill-on-invalid-dep=yes \
  "$study/scripts/submit.slurm" smoke "$run_root") &&
pilot_id=$(sbatch "${job_args[@]}" --job-name=ird-pilot \
  --dependency="afterok:${smoke_id%%;*}" --kill-on-invalid-dep=yes \
  "$study/scripts/submit.slurm" pilot "$run_root") &&
printf 'Run directory %s\nLocalization %s, smoke %s, pilot %s\n' \
  "$run_root" "$localization_id" "$smoke_id" "$pilot_id"
```

Use `squeue -u "$USER"` to check the jobs. The pilot report includes grouped
intervals, rollout variability and a projection of full extraction time from
measured overhead and generated-token counts. Inspect
`pilot-analysis/gate.json` and `pilot-analysis/resource_projection.json` before
submitting main. Use shared storage sized for roughly 80 GiB of activations
plus token records, numerical outputs, model weights and reserve. The full matrix may exceed one allocation. Resubmit the same main command
with the same run directory to continue from its completed cells. An
interrupted cell restarts from its first question.

```bash
sbatch "${job_args[@]}" --job-name=ird-main --time=3-00:00:00 \
  "$study/scripts/submit.slurm" main "$run_root"
```

Run `"$IRD_PYTHON" -m pytest -q inference_representation_dynamics/tests` for
model-independent checks and a tiny randomly initialized Llama integration
check. Interrupted attempts leave their files in place. Use a fresh run directory
for a complete replay.

## Outputs

Each extraction stage writes a manifest, a completion record with per-cell
runtime and per-dataset activations and metadata. Analysis saves the frozen
probe weights and preprocessing arrays, held-out per-rollout predictions,
validation selection records, layerwise tables, metrics with intervals and
paired IFT–control effects. The main cities figure has three panels for
refitted linear AUROC, fixed linear AUROC and behavioural accuracy under the
primary introspection framing. Supplementary panels cover other framings and
the replication dataset. Nonlinear and layerwise diagnostics remain in the
numerical outputs for interpretation. Smoke outputs are for implementation
verification only.
