# Random-layer semantic IFT reproduction

## Result

The primary localization effect reproduced. On the released 50-concept held-out
split, Llama-3.2-1B-Instruct increased from **9.42%** before IFT to **67.23%**
after three epochs, a **+57.82 percentage-point** gain. The paper reports
9.6% → 60.6%; this run's epoch-2 value, 61.89%, is especially close to the
reported endpoint.

| Epoch | Train loss | Localization | Strength comparison |
|---:|---:|---:|---:|
| 0 (pre-IFT) | — | 9.42% | 32.01% |
| 1 | 2.091 | 49.65% | **54.61%** |
| 2 | 1.285 | 61.89% | 52.11% |
| 3 | 0.954 | **67.23%** | 50.29% |

The unifying result is that IFT strongly teaches access to the injected signal,
but not uniformly. At epoch 3, localization was 90.9–98.3% at layers 3–12,
while layers 0 and 15 remained near 10% chance. Zero-shot strength comparison
peaked after epoch 1 and then weakened; the `(10,50)` pair fell to 9.9% even as
the weaker pairs remained above chance. Mean localization alone therefore
overstates how uniformly introspective access transfers across intervention
locations and strengths.

## Reproduction fidelity and deviations

- Exact base-model revision: `9213176726f574b556790deb65791e0c5aa438b6`.
- Released split, prompts, semantic-vector definition, layer set, LoRA
  architecture, optimizer settings, training schedule, and seed were retained.
- The public snapshot omitted its advertised vectors. The local generator
  extracts all requested hidden states from one forward pass; a direct check
  against the released extractor was bit-for-bit identical.
- Runtime used PyTorch 2.7.1, Transformers 4.53.2, PEFT 0.15.2, and Accelerate
  1.7.0. The released manifest pins PyTorch 2.5.1 and Transformers 4.46.3 but
  does not pin PEFT or Accelerate. This software difference is a plausible
  contributor to the 6.6-point overshoot at epoch 3.
- Optional MMLU/GSM8K/Winogrande evaluations were skipped because the released
  optional `lm_eval` dependency was absent. Their values are `NaN`; this does
  not affect the LoRA updates or introspection evaluations.
- The full run took approximately 65 minutes on one NVIDIA L4. No collapse was
  flagged. Four 43 MiB LoRA adapters were saved.

Primary metrics: `artifacts/random_semantic_seed42/all_metrics.json`  
Summary figure: `artifacts/random_semantic_seed42/ift_reproduction_summary.png`

