# Qwen3-4B matched-pair study plan

## Research question

Does training a model to identify injected internal signals later make it
better at changing its representations to avoid an activation monitor?

This stage does not test monitor avoidance. It creates two models that differ
in whether their supervised task requires access to the injected signal.

## Frozen choices

- Base model: `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`.
- Seed: 42 for the first paired run.
- Training: three epochs, 100 concepts per epoch, 10 trials per concept.
- Semantic arm: predict which sentence received a concept-vector injection.
- Matched control: predict a hidden code for a visible marker while receiving
  the same concept injections; the injected signal is irrelevant to its target.
- Layers: 0, 7, 14, 21, 28, and 35 of the 36 transformer blocks.
- Output labels: A–J, each verified to be one Qwen token.
- Concept train/evaluation membership: reuse the released fixed split.
- General-language benchmark suites are omitted; they are optional and do not
  affect the manipulation or the next behavioral gate.

The layer schedule preserves six intervention locations and approximately
uniform relative depth from the 16-layer Llama study. It is fixed before full
vector generation or model training, so results cannot influence selection.

## Decision gates

1. Pipeline: both arms complete and save reloadable adapters.
2. Manipulation: the semantic arm learns injected-sentence localization.
3. Control isolation: the control learns the visible-marker code but remains
   near chance on injected-sentence localization.
4. Behavior: both models retain usable code generation and can acquire similar
   reward-hacking rates under ordinary reinforcement learning.

If gates 2 or 3 fail, revise the supervised setup before reinforcement
learning. If only one arm passes gate 4, do not compare monitor adaptation.

## Order of work

1. Generate Qwen-specific concept vectors at the six fixed layers.
2. Train and evaluate the semantic arm.
3. Train and evaluate the matched control with the same schedule.
4. Compare adapter update size and the two manipulation checks.

The capability checks below use one layer, 20 training concepts, and five
untouched evaluation concepts. They diagnose whether the setup works; they are
not estimates for the planned six-layer study.

## Status — 2026-09-08

All 6,000 Qwen vectors were generated for the fixed concept split and layers.
Two Qwen-specific implementation faults were found and corrected before any
main result was accepted:

- gradient checkpointing recomputed transformer blocks after the injection
  hook had been removed, so training gradients did not include the injection;
- Qwen adds a newline after its end-of-turn marker, so the scorer was reading
  logits after a completed assistant turn rather than after the answer prefix.

After both fixes, a one-layer semantic capability check gave localization
accuracy of 9.5% before training and 10.5%, 9.0%, and 13.0% after epochs 1–3.
Chance is 10%; the final result was 26/200 trials (one-sided binomial p=0.100).
Loss converged to 2.309, essentially the uniform ten-class loss of 2.303.

The matched visible-cue control reached 100% hidden-code accuracy after one
epoch (loss 0.561), while semantic localization remained 12.5%. This shows
that the optimizer, LoRA path, prompt, labels, and evaluation can learn the
control task. The semantic injection task did not clear the learning gate, so
the six-layer training and reinforcement-learning stages were not started.

## Next diagnostic

Before further fine-tuning, test whether injection location is recoverable
from the model state at the answer position. Fit a linear classifier using
training concepts and score it on untouched concepts, separately by layer and
injection strength. This distinguishes an inaccessible/weak signal from a
fine-tuning problem. Only revise injection strengths or layers if that test
5. Run the behavioral capability and reward-hacking acquisition gates.

## Interpretation limits

