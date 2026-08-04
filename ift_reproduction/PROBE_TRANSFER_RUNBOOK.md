# IFT checkpoint-transfer probe experiment

## Question and primary claim

Does training introspective localization change the accessibility of an
unrelated factual-truth representation to a probe trained before IFT?

The primary estimand is the change in held-out CounterFact AUROC of a frozen
pre-IFT L2-logistic probe:

```text
ΔAUROC = AUROC(pre-trained probe on epoch-3 activations)
       − AUROC(pre-trained probe on pre-IFT activations)
```

The transformer layer and logistic regularization are selected using pre-IFT
validation data only. Test groups are never used for selection. A degradation
is supported when the grouped-bootstrap 95% interval for ΔAUROC excludes zero
on the negative side.

## Data and representations

- Primary: CounterFact, 600 paired subject–relation groups (1,200 statements).
- Replication: OpenBookQA, 600 paired question groups (1,200 statements).
- Labels are balanced within every group (one true/correct, one false/incorrect).
- Existing group-disjoint train/validation/test assignments are frozen.
- The rendered neutral prompt and token IDs are identical across checkpoints.
- Representation: float16 post-block hidden state at the final factual-statement
  token, for all 16 transformer layers.
- Checkpoints: pre-IFT and random-semantic IFT epochs 1, 2, and 3.

Expected activation storage is approximately 300 MiB per dataset, with a
mandatory 4 GiB free-space reserve.

## Probe architectures

1. L2 logistic regression (primary).
2. Mass-mean direction (low-capacity control).
3. One-hidden-layer MLP, width 16, ReLU, dropout 0.2, five deterministic seeds,
   early-stopped on the source checkpoint's validation split.

For every architecture, train-source × evaluation-target transfer matrices are
reported. The primary row freezes probes trained on pre-IFT activations.
Checkpoint-retrained diagonal performance distinguishes coordinate drift from
loss of decodable truth information:

- frozen decreases, retrained remains high → representational drift;
- both decrease → reduced decodability/information;
- neither decreases → IFT preserves probe accessibility.

## Secondary analyses

- Full checkpoint trajectory rather than endpoint alone.
- OpenBookQA replication.
- Mass-mean and shallow-MLP architecture sensitivity.
- Layerwise frozen-logistic transfer.
- Reverse checkpoint transfer, reported descriptively.

Grouped bootstraps resample paired test groups and preserve the same sampled
groups across checkpoints when estimating ΔAUROC.

## Commands

```bash
cd /root/eval_of_probes

probe_introspection_poc/.venv/bin/python \
  ift_reproduction/scripts/extract_probe_transfer.py

probe_introspection_poc/.venv/bin/python \
  ift_reproduction/scripts/analyze_probe_transfer.py

probe_introspection_poc/.venv/bin/python \
  ift_reproduction/scripts/plot_probe_transfer.py
```

