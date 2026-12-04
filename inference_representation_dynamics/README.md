# Inference-time compute and factual representations

Does learned access to injected activations affect how readily factual labels
can be decoded as inference-time compute increases with fixed model weights?
The study pairs the original Llama-3.2-1B-Instruct with its semantic IFT and
matched visible-marker epoch-3 adapters. See the [analysis
protocol](PREREGISTRATION.md) and [verification status](RESULTS.md).

## Follow-up research goal: in-context instruction about internal representations

Test whether increasing the amount of actionable mechanistic-interpretability
instruction in context changes factual decodability at fixed input length and
generated reasoning length. Ask whether the semantic IFT checkpoint responds
differently from the matched visible-marker checkpoint, with the original
model as a reference. Keep weights fixed. Count input instruction tokens and
generated reasoning tokens separately. The follow-up's main axis is instruction
dose. Generated reasoning length is a controlled compute variable and can be
varied independently in a secondary analysis.

The completed pilot varied only the **cap on generated reasoning tokens** at a
fixed prompt family. Its primary plot shows introspection prompts throughout.
The base Llama curve is a model condition. Neutral is the ordinary factual
classification wording with the shared reasoning and answer instructions,
and appears in `cities_supplement.png`. The neutral-by-budget interaction can
account for a budget effect common to both prompt families under an additivity
assumption. The pilot did not equalize realized generation lengths, vary the
amount of operational knowledge, or identify its controlled effect. The brief
transformer explanation in the original main configuration is a conceptual
prompt and was outside the completed pilot. The follow-up is prospective and
needs a fresh, sealed confirmatory holdout.

### Controlled comparison

- **Instruction dose.** Start with zero, one and three distinct actionable
  units. Define a unit as an independently reviewable procedure or worked
  example with a target, an operation, and a checkable prediction. Build
  nested, counterbalanced bundles so the high dose adds units. Include
  paraphrases and repeat-only variants to separate new content from repetition
  and to check dependence on wording and order.
- **Input length.** Use the exact same total rendered token count, message
  layout, example count and answer location at every dose within a length
  stratum. Replace unused slots with matched technical control material.
  Use both unrelated technical procedures and conceptual mechanistic
  background with operational steps omitted as controls. Match format,
  difficulty and worked-example structure. Cross short and long templates
  with fixed dose in a separate length-control comparison. An increase in
  context length always has a content and position implementation, so report
  length effects relative to those specified controls and placements.
- **Generated length.** Begin with exact 0- and 64-token continuations crossed
  with dose and content. For the nonzero condition, use an identical stopping
  intervention in every arm so EOS cannot shorten the prefix. Append the
  same answer cue at the matched token position. Audit forced-continuation
  artifacts and factual performance. Keep a natural-EOS sensitivity run and
  report its realized lengths. Comparing equal realized lengths after
  natural stopping can select on the instruction's effects.
- **Estimand.** Compare high dose against its zero-dose matched control at
  the same rendered input length and exactly 64 generated tokens. Estimate
  the paired IFT-minus-control difference in those AUROC contrasts on held-out
  questions. Report the 0-token result and the dose-by-generated-length
  interaction separately. Retain answer validity, forced-choice accuracy,
  correct-answer probability and question-clustered intervals. Set a
  behaviour-preservation margin before opening the new holdout. A decodability
  change accompanied by factual degradation leaves the mechanism unresolved.

### Collecting and testing the instruction material

Start from original research on activation interventions, introspective
localization, probe selectivity, and robustness failures. Extract the tested
operation, its equipment requirements (text, activation access or an external
optimizer), expected signature, limitations, and evidence. Record the pinned
source, section, permitted reuse, unit ID, prerequisites and token count.
Write original worked examples on synthetic concepts or disjoint factual
items. Cross-review each unit for technical accuracy, actionability, answer
leakage and plausible execution from text alone. External activation
interventions belong in the experimental harness as positive controls. Their
published results do not establish that the text-only model can perform them.
[IFT](https://arxiv.org/abs/2607.14111) ·
[Introspection and concept injection](https://arxiv.org/abs/2601.01828) ·
[Probe selectivity controls](https://aclanthology.org/D19-1275/) ·
[Activation obfuscation](https://arxiv.org/abs/2412.09565)

Start with examples distinguishing residual-stream interventions from changes
in reported answers, linear readout transfer from refitted decodability, and
nonlinear readout failure from loss of behaviour. Use synthetic activation
fixtures to verify that the measurement pipeline detects known changes. For
example, a label-independent orthogonal rotation should preserve refitted
linear recoverability while a frozen direction may lose transfer. Evaluate
curriculum comprehension on disjoint items and instrument activations at the
pre-answer position. Keep evaluation probe weights, gradients, test labels
and feedback outside the model's context. Stop before scaling if the
curriculum fails comprehension, matched prompts violate token constraints,
positive controls fail, or baseline accuracy or validity is inadequate.

Use reviewed unit count as the initial dose measure. A secondary
information-theoretic measure can score the reduction in predictive
cross-entropy, in bits, on prewritten held-out questions about the procedures
relative to matched controls. Fix the scorer, calibration and reference
questions before evaluation, and state that the measure estimates information
about those questions. Prompt surprisal or compressed length can describe the
text but may increase with irrelevant material.

### Nonlinear probe for the follow-up

Use one hidden layer with **16 ReLU units** and one scalar logit. Reuse the
existing MLP training pipeline and five seeds. Select one shared decoder-block
layer per dataset by mean validation AUROC across the three model arms using
only neutral zero-generation data, with ties going to the lowest block index.
Freeze this layer and width before intervention evaluation. Use the same
layer for the matched refitted logistic comparison, retain layerwise linear
results as a relocation check, and run fixed and refitted MLP variants at
that layer. Match training rows and grouped splits across conditions and
fit preprocessing on training data only. Choose MLP stopping epochs using
validation only and include a group-preserving randomized-label diagnostic.
The prior pilot chose the MLP layer from each cell's validation-selected
linear layer. The shared layer rule applies to the follow-up.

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
