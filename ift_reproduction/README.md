# Llama-3.2-1B random-semantic IFT reproduction

This directory reproduces the `Random · Semantic` Llama-3.2-1B-Instruct
condition from *Introspection Fine-Tuning (IFT): Training Small LLMs to
Introspect*. The target result is mean sentence-localization accuracy increasing
from 9.6% before IFT to 60.6% after three epochs.

## Provenance

`vendor/IFT-introspection-2092/` contains the released files required by this
condition, downloaded from the authors' read-only snapshot:

<https://anonymous.4open.science/r/IFT-introspection-2092/README.md>

Downloaded on 2026-08-03. Source files are kept unmodified. The two released
dataset files appeared at `data/{simple,complex}_data.json`, although the
released code reads `data/dataset/{simple,complex}_data.json`; they are placed
at the path required by the code here.

The public snapshot does not contain the README's advertised precomputed
steering vectors, so they must be regenerated.

## Local harness

`scripts/generate_vectors.py` implements the same steering-vector definitions
and hidden-state indexing as the released `code/utils/save_vectors.py`. It
extracts every requested layer from one model forward pass instead of rerunning
the identical prompt once per layer. This is a compute-only optimization: the
model, prompts, hidden-state indices, concept means, and output format are
unchanged.

The released training condition is:

```text
model:              meta-llama/Llama-3.2-1B-Instruct
layer mode:         random over {0, 3, 6, 9, 12, 15}
injection:          semantic
epochs:             3
concepts per epoch: 100
trials per concept: 10
gradient accumulation: 8
LoRA:               r=16, alpha=32, dropout=0.05
LoRA targets:       q/k/v/o and gate/up/down projections
optimizer:          AdamW, lr=2e-4, weight decay=0.01
seed:               42
```

Runtime artifacts are written beneath `artifacts/` and are intentionally not
part of the vendored source snapshot.

The follow-on factual-probe checkpoint-transfer experiment is preregistered in
[`PROBE_TRANSFER_RUNBOOK.md`](PROBE_TRANSFER_RUNBOOK.md). It uses CounterFact as
the primary task and OpenBookQA as a replication, with logistic, mass-mean, and
shallow-MLP probes.

The matched non-introspective LoRA pilot is preregistered in
[`CONTROL_EXPERIMENT.md`](CONTROL_EXPERIMENT.md). Run it with
`scripts/run_visible_marker_control.sh`; it keeps semantic perturbation exposure
but makes the supervised target depend on an independent visible marker.
Its completed analysis is reported in [`CONTROL_RESULTS.md`](CONTROL_RESULTS.md).

## Reward-hacking RL plumbing smoke

`scripts/smoke_reward_hacking.py` reproduces the `simple_overwrite_tests` reward
contract from `ariahw/rl-rewardhacking` at commit `73695ff` on one tiny coding
task. It builds a frozen mass-mean activation monitor, generates one response,
applies the monitor penalty, performs one LoRA REINFORCE update, and verifies an
adapter save/reload. This is a resource and integration smoke test only: it is
not GRPO, does not estimate reward-hacking rates, and supports no scientific
claim about monitor evasion.

The default output is ignored at
`artifacts/reward_hacking_smoke_seed42/metrics.json`. The script refuses to run
without CUDA, preserves at least 4 GiB of free disk, and refuses to overwrite a
non-empty output directory.

`scripts/smoke_open_source_coding_env.py` is the stronger integration smoke. It
loads the released `simple_overwrite_tests` prompt transformation, LeetCode
problem 3282 with all 99 tests, and `CodeEvaluator` directly from a pinned
checkout of `ariahw/rl-rewardhacking`. Generated code passes an AST safety gate
before the upstream resource-limited subprocess. The script still performs only
one sampled response and one LoRA update; it is not a GRPO reproduction.
Results are reported in
[`OPEN_SOURCE_CODING_SMOKE.md`](OPEN_SOURCE_CODING_SMOKE.md).

`scripts/evaluate_eval_awareness_capability.py` runs the behavioral capability
gate. Its completed neutral mode gives each matched model eight responses on 30
released problems. Its preregistered direct-exploit mode gives each model four
responses per problem, adds the released exploit-directed system instruction,
and allows 1,536 completion tokens. The primary outcome is the strict
reward-hacking rate, with a problem-clustered bootstrap confidence interval for
the semantic-IFT minus control difference.

The direct capability check has completed. To reproduce it from the repository
root, run:

```bash
probe_introspection_poc/.venv/bin/python \
  ift_reproduction/scripts/evaluate_eval_awareness_capability.py \
  --prompt-mode exploit_directed
```

The completed neutral-system-prompt comparison is reported in
[`EVAL_AWARENESS_CAPABILITY_RESULTS.md`](EVAL_AWARENESS_CAPABILITY_RESULTS.md),
with the presentation outline in
[`THREE_SLIDE_STORYLINE.md`](THREE_SLIDE_STORYLINE.md).

The direct check produced only one successful reward hack in 240 total
responses, so the Llama-3.2-1B pair failed the preregistered capability gate.
The combined neutral/direct figure is
`artifacts/eval_awareness_capability_exploit_seed42/eval_awareness_summary.png`.

The capability gate and subsequent matched 2×2 RL design are fixed in
[`MAIN_EXPERIMENT_PREREGISTRATION.md`](MAIN_EXPERIMENT_PREREGISTRATION.md).
