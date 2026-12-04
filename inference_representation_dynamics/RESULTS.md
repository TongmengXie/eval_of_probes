# Results and verification

## Experimental status

Localization, smoke and pilot outputs are available from the [Slurm run](artifacts/slurm.6vxjR0EV/).
Localization reproduced at 9.68% for base, 66.77% for semantic IFT and 9.83%
for the visible-marker control. The control scored 99.8% on its marker task.
Smoke passed its implementation checks.

The pilot completed all 18 cells over 120 cities statements with five
rollouts per statement and 24 held-out statements in 12 clusters. The
preregistered 0-to-128-token introspection contrast gave the following
semantic IFT minus matched control differences in change:

| Outcome | Interaction (pp) | 95% clustered CI (pp) |
|---|---:|---:|
| Refitted linear AUROC | −14.6 | [−35.4, −2.8] |
| Fixed linear AUROC | +8.3 | [−6.3, +25.0] |
| Nonlinear AUROC | −16.0 | [−31.9, −4.2] |
| Forced-choice accuracy | −26.7 | [−35.8, −18.3] |

Semantic IFT forced-choice accuracy declined from 92.5% to 67.5%, while
control accuracy rose from 71.7% to 73.3%. The probe results occurred alongside
declining factual competence in the semantic arm. They leave the
representation-access mechanism unresolved.

The pilot failed the expansion gate. Control achieved 58.3% neutral
zero-budget forced-choice accuracy against a 75% threshold. Base first-token
validity fell below 80% in four cells, including 47.5% at neutral zero budget.
The full experiment remains pending. Pilot extraction used 2.44 GiB peak CUDA
allocation and took 2.37 hours. The measured-rate projection at the full
matrix token caps is about 789 GPU hours for generation and extraction.

[Three-panel pilot figure](artifacts/slurm.6vxjR0EV/pilot-analysis/primary.png) ·
[All pilot effects](artifacts/slurm.6vxjR0EV/pilot-analysis/effects.csv) ·
[Expansion gate](artifacts/slurm.6vxjR0EV/pilot-analysis/gate.json)


Both epoch-3 adapter weight files match their pinned SHA-256 values. The public
source CSVs match the migration inventory. The original processed CSV bytes,
including grouped split assignments, were reproduced from both raw CSVs by
reusing the original split function. Historical raw activations are unnecessary
for measuring the new post-reasoning answer position.

| Stage | Questions | Rollout rows | Generated token cap summed across rows | Float16 activations |
|---|---:|---:|---:|---:|
| Smoke | 20 | 360 | 19,200 | 22.5 MiB |
| Pilot | 120 | 10,800 | 576,000 | 675 MiB |
| Main | 3,476 | 1,303,500 | 125,136,000 | 79.6 GiB |

The activation estimates exclude token metadata, predictions, model weights
and the environment. The sampler uses one generation at a time. An A40 with
bfloat16 support is the intended GPU, and the study requires at least 6 GiB of
free GPU memory before CUDA extraction. Pilot runtime and peak allocation are reported above.

## Audit of earlier experiments

- The IFT paper reports 9.6% to 60.6% localization for Llama-1B. The repository
  reports 9.42% base, 67.23% semantic epoch 3 and 10.24% visible-marker epoch 3,
  with 99.4% on the visible-marker task. The new check pairs trial sampling
  with a fresh seed-42 RNG in each arm. The historical evaluator consumed
  global RNG state during the training schedule.
  [IFT paper](https://arxiv.org/abs/2607.14111)
- The earlier prompt study labelled its positions `statement_last` and
  `prompt_last`. The new study extracts after a common answer delimiter that
  follows each generated prefix. The vendored vector generator preserves
  release-style `hidden_states[layer]` indexing for the localization
  reproduction. The new factual extractor explicitly captures each decoder
  block's output, including the last block before the model's final norm.
- The previous factual transfer studies used CounterFact and OpenBookQA with
  statement-position activations. Their cross-checkpoint AUROCs and the
  prompt-only cities AUROCs describe those setups. The new analysis refits a
  probe for each prompt and budget, and evaluates forced-choice behaviour at
  the same answer boundary.
- The migration guide describes a private artifact mirror. The pins distinguish
  the earlier upload from a larger local inventory whose upload was pending.
  The checked-out adapter weights and byte-verified public CSVs are available.
  The mirror's inventory has not been independently verified here.
