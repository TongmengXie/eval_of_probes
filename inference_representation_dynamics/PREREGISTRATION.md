# Inference-time compute and factual decodability

Protocol specified before any study model outputs were generated. The frozen
comparison applies to the Llama-3.2-1B-Instruct base and two pinned seed-42
epoch-3 adapters. Only probe parameters are fitted in this study.

## Primary comparison

Use Geometry of Truth cities and the introspection prompt family. Estimate the
semantic IFT minus visible-marker control difference in the change in held-out
refitted linear AUROC between requested budgets of 0 and 128 tokens:

```text
(AUROC_IFT,128 − AUROC_IFT,0) − (AUROC_control,128 − AUROC_control,0)
```

A negative interaction supports a greater decrease in accessible linear truth
signal in the semantic arm under the tested conditions. Use a two-sided paired
95% confidence interval. Compare this interaction with the corresponding
neutral-prompt interaction as a secondary test of prompt specificity. The
educational control provides the corresponding secondary comparison for the
interpretability-informed prompt. Treat other budgets and larger_than as
secondary. Use the base model for reference. Primary inference uses requested
budget, since actual length can respond to the manipulation.

## Fixed and refitted probes

Reuse the original question-group splits with city or unordered number pair as
the cluster. Assign all rollouts and paraphrases of a question to its original
split. For each model and dataset, select a single fixed logistic probe using
neutral 0-token training and validation activations. Freeze its weights,
scaling, regularization and layer. Independently refit logistic probes at every
layer for every cell. Reuse the same L2 grid, training rows, scaling and
validation AUROC criterion. Break validation ties by smaller C and lower layer
index. Average rollout logits by question before logistic validation and held-out
AUROC. Report selected layers and all layerwise held-out AUROCs, including
refitted performance at the fixed probe's selected layer.

Use the existing width-16 ReLU MLP with dropout, AdamW and early stopping on
group-disjoint validation rollout AUROC. Use the condition's selected linear
layer, the same training rows as the logistic probe and the five specified
seeds. Average the MLP logits across replicates and question rollouts before
computing test AUROC. Assess nonlinear accessibility for this specified
diagnostic architecture and layer.

## Behaviour and uncertainty

Choose True or False by their answer-token probability mass, report forced-choice
accuracy, and score answer validity independently using the unrestricted greedy
first token. Preserve correct-answer log probability, actual lengths, early
termination, malformed continuations and full token-level metadata. Average
each measure over the question's rollouts. Requested budget is a sampling cap.
Zero skips generation. Exclude terminal EOS from the reasoning prefix and
retain it in the generated-token count. An early stop requires fewer generated
tokens than the cap. Flag an embedded special token or a premature final answer
cue as a malformed continuation. Include all rollouts in the primary analysis.

Generate 5,000 percentile bootstrap draws over original question groups.
Each draw reuses the same group multiplicities across arms, prompts and budgets.
Estimate uncertainty conditional on frozen model checkpoints and fitted probes.
Report per-cell intervals and both IFT–control differences and budget
interactions. Report within-question rollout variability, which combines seed
and prompt wording variation for families with five paraphrases. Small pilot
intervals are diagnostic. The fixed protocol and splits allow the pilot test
groups to reappear in the complete dataset. Any protocol changes following
pilot inspection require a fresh confirmatory holdout or an exploratory label.

## Stage gates and interpretation

Run the vendored localization evaluator on all 50 held-out concepts, six
injection layers, four strengths and ten trials per cell. Use the same
deterministic trial sample in each arm. Require each localization result within
five percentage points of the repository reference. Also require the control
checkpoint to reproduce its visible-marker code score within five percentage
points. The smoke stage checks the
pipeline end to end on 20 questions. It generates technical outputs for test
inspection. The pilot uses 120 label-balanced cities questions and five
rollouts per question. For expansion, require at least 75% neutral zero-budget
forced-choice accuracy and 0.80 neutral zero-budget refitted AUROC per arm, and
at least 80% first-token answer validity across pilot cells. Review runtime,
storage, variance and alignment before submitting the full matrix.

Interpret a decline in fixed AUROC alongside preserved refitted AUROC as
consistent with representation drift. If refitted linear AUROC declines and
the MLP retains performance, the pattern supports reduced linear decodability
under the evaluated probes. Declines in both motivate the narrower conclusion
that decodability decreased across the tested architectures. If factual
behaviour also declines, capability degradation remains an alternative
explanation. Layerwise estimates can reveal redistribution across layers.
Prompt wording and localization scores do not establish genuine introspection or
intentional activation control. The adapters each represent a single training
seed, and the original matched control had a roughly 7% larger effective update.
