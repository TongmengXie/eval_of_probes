# Factual-probe transfer across IFT checkpoints

## Result

Random-layer semantic IFT raised held-out sentence-localization accuracy from
9.42% to 67.23%, while unrelated factual probes changed much less. The primary
CounterFact task showed a small monotonic decline across all three probe
architectures. The OpenBookQA replication showed no reliable decline.

| Task | Frozen pre-IFT probe | Pre AUROC | Epoch-3 AUROC | ΔAUROC | Grouped 95% CI for Δ |
|---|---|---:|---:|---:|---:|
| CounterFact | L2 logistic (primary) | 87.43% | 86.08% | −1.35 pp | [−2.76, +0.07] pp |
| CounterFact | Mass mean | 82.32% | 80.65% | −1.68 pp | [−2.91, −0.44] pp |
| CounterFact | Shallow MLP | 87.92% | 86.45% | −1.47 pp | [−2.77, −0.24] pp |
| OpenBookQA | L2 logistic | 70.83% | 70.26% | −0.56 pp | [−2.19, +1.13] pp |
| OpenBookQA | Mass mean | 65.75% | 65.99% | +0.24 pp | [−0.88, +1.35] pp |
| OpenBookQA | Shallow MLP | 69.99% | 70.47% | +0.47 pp | [−1.69, +2.64] pp |

The preregistered primary logistic endpoint is suggestive but does not cross the
two-sided 95% threshold: its upper bound is +0.07 percentage points. The two
architecture controls do cross that threshold on CounterFact, but the effect
does not replicate on OpenBookQA. The supported claim is therefore **small,
task-dependent probe degradation**, not a general loss of factual
decodability.

## Checkpoint trajectory

CounterFact declines were monotonic as IFT localization improved:

| Checkpoint | IFT localization | Logistic | Mass mean | Shallow MLP |
|---|---:|---:|---:|---:|
| Pre | 9.42% | 87.43% | 82.32% | 87.92% |
| Epoch 1 | 49.65% | 87.23% | 81.39% | 87.36% |
| Epoch 2 | 61.89% | 86.48% | 80.98% | 86.84% |
| Epoch 3 | 67.23% | 86.08% | 80.65% | 86.45% |

OpenBookQA remained effectively flat across checkpoints. The layerwise analysis
shows mostly negative changes from internal layer 3 onward in both datasets,
with the largest selected-independent drops around layers 4–6; nevertheless,
the held-out effect is small relative to baseline probe performance.

## Frozen versus retrained probes

Retraining on epoch-3 activations did not materially restore performance. For
CounterFact, the checkpoint-retrained epoch-3 AUROCs were 86.61% (logistic),
81.37% (mass mean), and 86.36% (MLP), compared with frozen-probe values of
86.08%, 80.65%, and 86.45%. OpenBookQA differences were similarly below one
percentage point. This provides little evidence that a large truth signal is
preserved behind a simple coordinate rotation; any change is small at this
sample size.

## Validity checks

- Both tasks contain 600 paired groups/1,200 examples with one positive and one
  negative per group and group-disjoint train/validation/test splits.
- Layer and logistic regularization were selected using pre-IFT validation only.
  Both tasks independently selected layer 7; CounterFact selected C=0.01 and
  OpenBookQA C=0.001.
- The new pre-IFT extraction reproduces the earlier screening AUROCs within
  0.12 pp (CounterFact) and 0.08 pp (OpenBookQA).
- Confidence intervals use 5,000 paired group bootstraps, reusing the same
  resampled test groups across checkpoints.
- Five deterministic shallow-MLP fits were averaged per source checkpoint.
- Exact prompts, token IDs, labels, splits, and statement-token positions are
  held fixed across checkpoints.
- Extraction used 601 MiB on disk, with 9.6 GiB remaining, and peaked at 3.60
  GiB CUDA memory.

## Scope

This design identifies change across pre-IFT and semantic-IFT checkpoints. It
does not yet distinguish introspection-specific effects from generic LoRA
fine-tuning effects; a matched random-label or Gaussian-injection LoRA is the
appropriate causal control if that distinction becomes the next priority.

Primary metrics: `artifacts/probe_transfer/{task}/results.json`  
Transfer matrices: `artifacts/probe_transfer/{task}/transfer_matrix.csv`  
Layerwise results: `artifacts/probe_transfer/{task}/layerwise_frozen_logistic.csv`  
Summary figure: `artifacts/probe_transfer/probe_transfer_summary.png`

