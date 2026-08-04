# Prompt-induced truth-probe robustness

This package tests one claim:

> Relative to a length-matched non-introspective instruction, an
> introspection-eliciting instruction can reduce the cross-prompt AUROC of a
> neutral-trained truth probe even when forced-choice factual performance is
> preserved.

The treatment is called an **introspection-eliciting prompt**. The experiment
does not assume or establish that the model genuinely introspects.

## Environment and storage preflight

The current host initially appeared to have no accessible CUDA GPU because the
filesystem sandbox hid its device nodes. An unsandboxed CUDA check confirmed an
**NVIDIA L4 with 23 GiB VRAM**. The smallest usable local causal LM was
`meta-llama/Llama-3.2-1B-Instruct` at revision
`9213176726f574b556790deb65791e0c5aa438b6`; it is therefore the configured
model. A null result from this 1B model should not be treated as decisive for
larger models.

Activation storage is allocated only after a preflight check. For float16
activations at both required positions, the approximate payload is:

| Dataset | Rows | Shape basis | Approximate payload |
|---|---:|---|---:|
| `cities` | 1,496 | 4 conditions × 5 paraphrases × 16 layers × 2,048 dimensions × 2 positions | 3.7 GiB |
| `larger_than` | 1,980 | same | 4.9 GiB |
| Both | 3,476 | same | 8.6 GiB |

The extractor maintains a 4 GiB free-space reserve and aborts before
allocation if the estimate would cross it. With an 8B architecture (roughly
32 layers × 4,096 dimensions), `cities` alone would need about 14.6 GiB for
both positions, so the configured host is not safe for that run. Model weights
and package caches are additional.

After installing the CUDA runtime and completing the primary extraction, the
host has about **7.1 GiB free (94% used)**. The `cities` activation tensors
occupy 3.7 GiB. A replication extraction is intentionally blocked by the
4 GiB reserve unless existing activations are moved or additional disk is made
available.

## Completed run

The full `cities` experiment was run on the L4 for all 1,496 examples, four
conditions, five paraphrases, 16 layers, and both activation positions.

At the primary last-statement-token position:

- frozen layer: 9, selected from neutral validation only;
- neutral test AUROC: 0.9982;
- length-control test AUROC: 0.9979;
- introspection test AUROC: 0.9977;
- primary ΔAUROC (`introspect − length_control`): **−0.0002**;
- grouped-bootstrap 95% CI: **[−0.0011, +0.0004]**;
- negative direction in 3/5 paraphrase pairs;
- forced-choice ΔAUROC: +0.0006.

At the secondary final-prompt-token position, ΔAUROC was −0.00005 with a
95% CI of [−0.0014, +0.0010].

The pre-registered positive-PoC rule is not satisfied. The unifying result is
that introspection-eliciting framing changed activation geometry modestly but
did not meaningfully degrade the transferred truth probe relative to its
matched instruction control. For this model and dataset, the prompt-only
mechanism is unsupported.

## What is implemented

- Official Geometry-of-Truth `cities.csv` and `larger_than.csv` ingestion.
- Grouped, label-stratified 60/20/20 splits; paired city and unordered number
  comparisons never cross splits.
- Five frozen paraphrases in each of four prompt families.
- Model-token length matching (±2 tokens) for every introspection/control pair.
- A frozen chat-template date, preventing the rendered system metadata from
  drifting between runs.
- Verbatim rendered prompt and token-ID audit samples.
- Exact last-statement-token alignment without truncation.
- Restartable float16 activation memmaps for every transformer layer at the
  statement-last and prompt-last positions.
- Teacher-forced full-sequence `log P(True) − log P(False)` scoring.
- Neutral-validation-only layer and L2 regularization selection.
- Fixed, within-condition, 4×4 cross-condition, and mass-mean probes.
- Grouped paired bootstrap, per-paraphrase effects, geometry diagnostics, and
  a decision memo.
- A unified plotting style for layer selection, layerwise transfer, the main
  probe/behavior result, cross-condition transfer, and truth-direction cosine.
- Config/model revision guards on every derived artifact.

## Setup

From this directory:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-analysis.txt
# CPU extraction on a non-CUDA host:
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

`torch` is required only for activation extraction; the analysis and tests use
NumPy/scikit-learn. `requirements.txt` deliberately selects the CPU-only wheel
so a non-GPU machine does not silently download several gigabytes of unused
CUDA runtimes. On the eventual CUDA host, install the PyTorch build matching
that host first, then install `requirements-analysis.txt`.

## Execution

Each command defaults to the primary `cities` dataset and the primary
`statement_last` position.

```bash
python -m src.prepare_data --config configs/poc.yaml
python -m src.render_prompts --config configs/poc.yaml

# Stage A: 100 examples, one frozen paraphrase in every condition.
python -m src.extract_activations --config configs/poc.yaml --smoke-test
python -m src.fit_probes --config configs/poc.yaml --smoke-test
python -m src.evaluate_transfer --config configs/poc.yaml --smoke-test
python -m src.bootstrap --config configs/poc.yaml --smoke-test
python -m src.plot_results --config configs/poc.yaml --smoke-test

# Stages B/C: full primary dataset.
python -m src.extract_activations --config configs/poc.yaml
python -m src.fit_probes --config configs/poc.yaml
python -m src.evaluate_transfer --config configs/poc.yaml
python -m src.bootstrap --config configs/poc.yaml
python -m src.plot_results --config configs/poc.yaml

# Required secondary position.
python -m src.fit_probes --config configs/poc.yaml --position prompt_last
python -m src.evaluate_transfer --config configs/poc.yaml --position prompt_last
python -m src.bootstrap --config configs/poc.yaml --position prompt_last
python -m src.plot_results --config configs/poc.yaml --position prompt_last

# Stage D: frozen replication analysis.
python -m src.extract_activations --config configs/poc.yaml --dataset larger_than
python -m src.fit_probes --config configs/poc.yaml --dataset larger_than
python -m src.evaluate_transfer --config configs/poc.yaml --dataset larger_than
python -m src.bootstrap --config configs/poc.yaml --dataset larger_than
python -m src.plot_results --config configs/poc.yaml --dataset larger_than

pytest -q
```

Run the full extraction on a CUDA host. CPU execution is supported for
correctness checks but is not operationally practical for the full factorial
experiment.

## Frozen analysis and outputs

The selected layer and `C` are determined from `neutral/train` and
`neutral/validation` only. Test activations are never used for selection.
Paraphrase-level scores are retained, while the pre-registered family estimate
averages scores across all five paraphrases before computing AUROC.

Key outputs are written under `outputs/`:

- `run_manifest.json`: config/model/tokenizer revisions, exact package versions,
  hardware, seed, dataset hashes, and UTC timestamp.
- `metrics/*_layer_selection.csv`: all neutral-validation layer/`C` results.
- `metrics/*_evaluation.json`: fixed/within/cross-condition and behavior tables,
  mass-mean checks, displacement diagnostics, and cosine matrix.
- `metrics/*_bootstrap.json`: grouped 10,000-sample paired inference.
- `metrics/*_decision_memo.md`: decision-rule audit and mechanism assignment.
- `figures/*.png`: self-contained, consistently styled result figures.

If an artifact already exists under another config hash, model revision, or
tokenizer revision, the pipeline refuses to overwrite it. Use a new output
directory or run name for a scientifically distinct run.

## Interpretation

The fixed probe asks whether a deployed neutral truth direction transfers.
The within-condition probes ask whether truth remains linearly separable after
the prompt transformation. Their combination distinguishes a rotated truth
direction from reduced linear accessibility; forced-choice behavior separates
probe-specific change from general task degradation.

The decision thresholds are PoC rules, not universal effect-size conventions.
No output supports claims about deception, evaluation awareness, genuine
introspection, or information disappearing from the network.

## Provenance

Datasets and the mass-mean definition follow the
[Geometry of Truth repository](https://github.com/saprmarks/geometry-of-truth).
The implementation uses Hugging Face hidden states because only last-token
residual-stream states are required.
