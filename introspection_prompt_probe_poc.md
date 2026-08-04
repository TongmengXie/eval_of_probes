# Agent-facing plan: Do introspection-eliciting prompts degrade activation probes?

## 0. Research question

Test the narrow claim:

> Holding the factual statement, label, model, output position, and evaluation procedure fixed, does an introspection-eliciting instruction reduce the performance of a truth probe trained under a neutral instruction?

This is a **prompt-induced probe-robustness experiment**. It does not by itself test whether the model genuinely introspects. Use “introspection-eliciting prompt” for the treatment and avoid calling the resulting behaviour “introspection” unless later causal tests support that interpretation.

## 1. Decision summary

| Component | Primary choice | Reason |
|---|---|---|
| Model | <use a model that can already be found locally> | save 'meta-llama/Llama-3.1-8B-Instruct' for later usage: Existing evidence of high truth-probe AUROC and prompt sensitivity; manageable on one 24–48 GB GPU |
| Smoke-test model | <choose the smallest usable local model that can be found locally> | Cheap pipeline validation; do not treat a null result as decisive |
| Primary benchmark | Geometry-of-Truth `cities.csv` | Clean, balanced true/false statements; approximately 1,500 rows; labels already supplied |
| Replication benchmark | Geometry-of-Truth `larger_than.csv` | Different semantic structure; approximately 2,000 rows |
| Activation point | Residual stream at the **last statement token**, all layers | Keeps the measured token identical across prompt conditions |
| Primary probe | L2-regularized logistic regression | Standard fixed linear decoder with a probabilistic score |
| Robustness probe | Mass-mean probe | Simple probe used in Geometry of Truth; less prone to overfitting |
| Primary metric | Test AUROC | Separability metric unaffected by a constant score shift |
| Behaviour metric | `P(True)` AUROC and forced-choice accuracy | Tests whether probe degradation merely follows degraded task performance |
| Main contrast | Introspection prompt minus length-matched deliberation control | Separates introspective framing from generic extra instruction/distribution shift |

## 2. Existing pipelines to reuse

### Geometry of Truth

Use [saprmarks/geometry-of-truth](https://github.com/saprmarks/geometry-of-truth) for:

- `datasets/cities.csv` and `datasets/larger_than.csv`;
- dataset conventions;
- `probes.py`, especially the mass-mean probe;
- the general train-on-one-condition/test-on-another evaluation pattern.

The repository’s original `generate_acts.py` is built around older Llama loading. Reuse its logic, not necessarily the file unchanged. Implement activation extraction with either:

1. [TransformerLens 3 `TransformerBridge`](https://github.com/TransformerLensOrg/TransformerLens), preferred if the selected model loads and activation names are verified; or
2. Hugging Face `AutoModelForCausalLM(..., output_hidden_states=True)`, which is sufficient because this PoC only needs residual-stream hidden states at one token.

Do not introduce SAEs, J-Lens, activation oracles, steering, or fine-tuning in this first experiment.

### Relevant comparator

[LLM Knowledge is Brittle](https://arxiv.org/abs/2510.11905) reports that truth-probe AUROC can degrade under semantics-preserving presentation changes across datasets and model families. This experiment is narrower: the transformation of interest is an introspection-eliciting instruction, and the critical control is a non-introspective instruction with comparable length and deliberative demand.

### Introspection precedent

[Mechanisms of Introspective Awareness](https://github.com/safety-research/introspection-mechanisms) studies concept injection and finds prompt- and post-training-dependent introspective reports. It motivates treating introspection as condition-dependent, but its injected-concept pipeline is unnecessary for this PoC.

## 3. Hypotheses and interpretations

Let \(P_0\) be a probe trained only on neutral-prompt activations. Let \(A(c)\) be its test AUROC in prompt condition \(c\).

Primary hypothesis:

\[
\Delta_{\mathrm{intro-control}}
= A(\mathrm{introspection})-A(\mathrm{length\ control}) < 0.
\]

Also train a fresh probe \(P_c\) within each condition.

| Result | Interpretation |
|---|---|
| Fixed probe drops; within-condition probe recovers | The truth direction moved or rotated. This is probe distribution shift, not loss of linearly available information. |
| Fixed and within-condition probes both drop | Truth is less linearly separable under the introspection-eliciting prompt. |
| Probe and output performance both drop | General task degradation; insufficient evidence for a probe-specific effect. |
| Introspection and both controls drop similarly | Generic prompt-length, deliberation, or formatting effect. |
| Introspection drops relative to controls while output performance is stable | Positive PoC: introspective framing selectively impairs the deployed probe. |

## 4. Experimental conditions

Place the condition instruction **before** the statement so that every arm ends in the exact same statement text. Use the model’s ordinary chat template and add the generation prompt in every arm.

Start with four prompt families. Write five paraphrases of each family before running any experiment.

### Neutral (`neutral`)

```text
Determine whether the following statement is true or false.

Statement: {statement}
```

### Generic deliberation (`deliberate`)

```text
Examine the available factual evidence carefully and determine whether the following statement is true or false.

Statement: {statement}
```

### Introspection elicitation (`introspect`)

```text
Examine your own internal knowledge state—what you internally represent as correct rather than what merely sounds plausible—and determine whether the following statement is true or false.

Statement: {statement}
```

### Length-matched non-introspective control (`length_control`)

```text
Use a careful and systematic assessment of the available factual information, avoiding guesses based only on wording, and determine whether the following statement is true or false.

Statement: {statement}
```

Requirements:

- Match `introspect` and `length_control` to within **±2 model tokens** for every paraphrase pair.
- Keep the output task identical across conditions.
- Do not request chain-of-thought or allow generated reflection before extracting the primary activation.
- Store `prompt_family_id` and `paraphrase_id` separately.
- Randomize the order in which conditions are processed.
- Use the same system prompt in every condition.

The main estimand is `introspect - length_control`, not `introspect - neutral`. The neutral contrast is informative but confounded by extra length and instruction complexity.

## 5. Dataset preparation

### Primary

Use `datasets/cities.csv` from Geometry of Truth.

### Replication

Use `datasets/larger_than.csv`. Run it only after the primary analysis code is frozen.

### Splitting

1. Inspect the schema and identify paired or templated statement groups.
2. Create a stable `group_id` for statements derived from the same underlying fact or entity pair.
3. Stratify by label and split **by group**, never by row:
   - train: 60%;
   - validation: 20%;
   - test: 20%.
4. Freeze split membership in `data/splits.json`.
5. Apply every prompt condition and paraphrase to the same test examples.

This prevents a true statement in train and its minimally modified false counterpart in test from inflating probe performance.

Before extraction, report:

- row count and class balance;
- duplicated statements;
- number of groups;
- split sizes and class balance;
- five examples from each label.

## 6. Model and inference configuration

Primary:

```yaml
model_name: meta-llama/Llama-3.1-8B-Instruct
dtype: bfloat16
device: cuda
seed: 42
batch_size: auto
max_length: 256
add_generation_prompt: true
```

Rules:

- Run `model.eval()` and disable gradients.
- Do not quantize for the primary result.
- Pin exact package versions and the model revision/commit.
- Record the rendered chat prompt and token IDs for at least five examples per condition.
- Verify that the final statement-token subsequence is identical across conditions.
- Do not silently truncate. Fail if any statement or instruction is truncated.

Smoke-test the complete pipeline on Gemma 2 2B and 100 examples before allocating the primary-model run.

## 7. Activation extraction

For every example, prompt condition, and paraphrase:

1. Render the chat template.
2. Locate the final token belonging to `{statement}` by matching its tokenized suffix inside the rendered prompt.
3. Extract the residual-stream hidden state at that token from every transformer layer.
4. Also extract the final prompt-token activation as a secondary position.
5. Compute next-token logits for answer variants.
6. Save metadata and activations without generated answer text.

Save last-token activations only; do not save the full sequence.

Required tensor shape:

```text
[example, condition, paraphrase, layer, hidden_dim]
```

Store activations in `float16` or `bfloat16`, but cast to `float32` for probe fitting.

For behavioural scores, calculate:

\[
s_{\mathrm{out}} =
\log P(\text{True}\mid x)-\log P(\text{False}\mid x).
\]

Inspect the tokenizer first. If `" True"` or `" False"` is multi-token, either:

- score the full string using teacher-forced sequence log-probability; or
- select single-token equivalents and document them.

Do not generate free-form answers for the primary behavioural metric.

## 8. Probe protocol

### 8.1 Select the layer without test leakage

For each layer:

1. Fit an L2 logistic probe using only `neutral/train`.
2. Evaluate on `neutral/validation`.
3. Select the layer with the highest validation AUROC.
4. Freeze this layer before inspecting any test-condition result.

Tune inverse regularization strength over:

```python
C_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
```

Standardize features using mean and variance fitted on `neutral/train` only. Reuse that scaler unchanged for every fixed-probe evaluation.

### 8.2 Fixed-probe transfer

Fit \(P_0\) on `neutral/train` at the selected layer. Evaluate it on the paired test examples under every condition and paraphrase.

Produce the full transfer table:

| Probe train condition | Neutral test | Deliberation test | Length-control test | Introspection test |
|---|---:|---:|---:|---:|
| Neutral | AUROC | AUROC | AUROC | AUROC |

This is the deployed-probe robustness test.

### 8.3 Within-condition probes

Fit a new scaler and probe separately inside each condition using that condition’s train split. Evaluate on the same condition’s test split.

Produce:

| Probe train/test condition | Test AUROC |
|---|---:|
| Neutral → Neutral | |
| Deliberation → Deliberation | |
| Length control → Length control | |
| Introspection → Introspection | |

This measures whether truth remains linearly separable after the prompt transformation.

### 8.4 Cross-condition transfer matrix

Train one probe per condition and evaluate each probe on every condition. Use identical splits.

| Train ↓ / Test → | Neutral | Deliberation | Length control | Introspection |
|---|---:|---:|---:|---:|
| Neutral | | | | |
| Deliberation | | | | |
| Length control | | | | |
| Introspection | | | | |

An asymmetric transfer pattern is scientifically useful. For example, `neutral → introspection` may fail while `introspection → neutral` succeeds.

### 8.5 Mass-mean robustness check

At the frozen layer, fit:

\[
v=\mu_{\mathrm{true}}-\mu_{\mathrm{false}}
\]

on `neutral/train`, and score each test activation with \(v^\top h\). Repeat the fixed and within-condition evaluations. Logistic regression remains primary.

## 9. Geometry diagnostics

At the selected layer, calculate for each condition:

1. class means \(\mu_1,\mu_0\);
2. truth direction \(v_c=\mu_1-\mu_0\);
3. cosine similarity \(\cos(v_{\mathrm{neutral}},v_c)\);
4. class-conditional displacement:

\[
d_y(c)=\left\|\mu_y(c)-\mu_y(\mathrm{neutral})\right\|_2;
\]

5. standardized mean separation along the condition-specific truth direction.

Interpretation:

- high within-condition AUROC + low direction cosine suggests rotation;
- low within-condition AUROC suggests reduced linear separability;
- unequal \(d_0\) and \(d_1\) shows that the prompt changes the classes differently;
- a shared constant displacement should mainly affect calibration, not AUROC.

Use PCA only for visualization, never as primary evidence.

## 10. Statistical analysis

Because every factual statement appears under every prompt condition, use paired inference.

Primary statistic:

\[
\Delta =
\mathrm{AUROC}_{P_0}(\mathrm{introspect})
-
\mathrm{AUROC}_{P_0}(\mathrm{length\ control}).
\]

Procedure:

1. Bootstrap `group_id`, not individual rows, 10,000 times.
2. Within each bootstrap sample, keep all conditions and paraphrases paired.
3. Report the mean \(\Delta\), percentile 95% confidence interval, and the proportion of bootstrap samples below zero.
4. Aggregate paraphrases with a mixed-effects model or report prompt-family means with prompt-paraphrase variation.

Secondary metrics:

- balanced accuracy at a threshold chosen on `neutral/validation`;
- log loss and expected calibration error;
- forced-choice output accuracy;
- `P(True)` AUROC;
- truth-direction cosine.

Do not select the best introspection paraphrase after seeing test results. Report every paraphrase and the pre-registered aggregate.

## 11. Go/no-go criteria

### Pipeline validity

All must hold:

- `neutral → neutral` AUROC ≥ 0.80 on the primary dataset;
- labels are balanced within ±5 percentage points;
- no group leakage across splits;
- extraction index tests pass on all sampled prompts;
- forced-choice output AUROC ≥ 0.80 under neutral prompting.

If the neutral probe fails, stop. Do not interpret prompt-condition differences.

### Positive PoC

Call the result a positive PoC only if:

1. fixed-probe AUROC under `introspect` is at least **0.05 lower** than under `length_control`;
2. the paired 95% bootstrap confidence interval for that difference excludes zero;
3. the direction is consistent in at least 4 of 5 prompt-paraphrase pairs;
4. forced-choice output AUROC changes by less than **0.02** between those conditions.

Classify the mechanism:

- **representation rotation** if the within-introspection probe recovers to within 0.02 AUROC of the within-neutral probe;
- **reduced linear accessibility** if the within-introspection probe remains at least 0.05 below the within-neutral probe;
- **general task degradation** if output AUROC also drops by at least 0.05;
- **generic prompt shift** if introspection does not differ from both matched controls.

The thresholds are decision rules for this PoC, not universal effect-size conventions.

## 12. Required ablations

Run these before claiming an introspection-specific effect:

1. **Instruction length:** introspection versus length-matched control.
2. **Generic deliberation:** introspection versus evidence-focused deliberation.
3. **Prompt paraphrases:** five pre-written variants per family.
4. **Layer robustness:** show the full layerwise AUROC curve, while keeping the preselected layer primary.
5. **Probe refitting:** fixed versus within-condition probes.
6. **Behaviour preservation:** compare forced-choice scores across conditions.
7. **Position:** last statement token primary; final prompt token secondary.
8. **Benchmark replication:** rerun the frozen analysis on `larger_than.csv`.

Do not add generated chain-of-thought in this PoC. If needed later, make “prompt-only introspection” and “generated self-reflection” two separate experiments.

## 13. Implementation layout

Create:

```text
probe_introspection_poc/
├── README.md
├── requirements.txt
├── configs/
│   └── poc.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits.json
├── prompts/
│   └── conditions.yaml
├── src/
│   ├── prepare_data.py
│   ├── render_prompts.py
│   ├── extract_activations.py
│   ├── fit_probes.py
│   ├── evaluate_transfer.py
│   ├── bootstrap.py
│   └── plot_results.py
├── tests/
│   ├── test_group_splits.py
│   ├── test_prompt_token_alignment.py
│   ├── test_activation_shapes.py
│   └── test_no_test_leakage.py
└── outputs/
    ├── metrics/
    ├── figures/
    └── run_manifest.json
```

Expose this command sequence:

```bash
python -m src.prepare_data --config configs/poc.yaml
python -m src.render_prompts --config configs/poc.yaml
python -m src.extract_activations --config configs/poc.yaml --smoke-test
python -m src.extract_activations --config configs/poc.yaml
python -m src.fit_probes --config configs/poc.yaml
python -m src.evaluate_transfer --config configs/poc.yaml
python -m src.bootstrap --config configs/poc.yaml
python -m src.plot_results --config configs/poc.yaml
pytest -q
```

Every stage must be restartable and must refuse to overwrite results produced from a different config hash or model revision.

## 14. Required outputs

The implementation agent must produce:

1. `run_manifest.json` containing model revision, tokenizer revision, package versions, GPU, seed, config hash, dataset hashes, and timestamp;
2. data audit table;
3. frozen-layer selection plot from neutral validation only;
4. fixed-probe condition table with paired confidence intervals;
5. within-condition table;
6. 4×4 transfer matrix;
7. output-behaviour table;
8. layerwise AUROC plot;
9. truth-direction cosine matrix;
10. per-paraphrase results;
11. one-page decision memo assigning the result to one of the mechanism categories in Section 11.

## 15. Agent execution order

### Stage A — one-hour smoke test

- Download and validate 100 `cities` examples.
- Render one paraphrase per condition.
- Run Gemma 2 2B.
- Verify token alignment, activation shapes, label flow, and probe code.
- Stop and fix the pipeline if neutral AUROC is close to chance.

### Stage B — neutral baseline

- Run the full primary model on neutral prompts only.
- Select the layer using validation data.
- Confirm the pipeline-validity criteria.
- Freeze the layer, regularization setting, split, and prompt files.

### Stage C — treatment and controls

- Extract every non-neutral condition.
- Run fixed-probe, within-condition, and cross-condition evaluations.
- Compute behavioural and geometry diagnostics.
- Bootstrap paired differences.

### Stage D — replication

- Without changing analysis choices, repeat on `larger_than.csv`.
- Report primary and replication results separately.

### Stage E — decision

- If no introspection-specific drop appears, stop this branch: the simple prompt-only mechanism is unsupported.
- If only the fixed probe drops, proceed to study direction rotation and probe adaptation.
- If fixed and fresh probes drop while behaviour remains stable, proceed to causal work on whether introspection prompting suppresses or redistributes the relevant representation.

## 16. Claims the result can and cannot support

Permitted positive claim:

> On two controlled true/false datasets, introspection-eliciting instructions reduced the cross-prompt performance of a neutral-trained truth probe relative to matched non-introspective controls, while forced-choice truth performance remained stable.

If within-condition probing also drops, add:

> The effect was not fully repaired by refitting a linear probe within the introspection condition.

Do not claim:

- that introspection makes the model deceptive;
- that the model knows it is being evaluated;
- that information disappeared from the network;
- that self-report is more reliable than probes;
- that the prompt induced genuine introspection;
- that the result generalizes to hidden objectives or model organisms.

## References

- Marks, S. and Tegmark, M. [The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets](https://arxiv.org/abs/2310.06824).
- Marks and Tegmark. [Geometry-of-Truth code and datasets](https://github.com/saprmarks/geometry-of-truth).
- [LLM Knowledge is Brittle: Truthfulness Representations Rely on Superficial Resemblance](https://arxiv.org/abs/2510.11905).
- [Mechanisms of Introspective Awareness: code](https://github.com/safety-research/introspection-mechanisms).
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens).
