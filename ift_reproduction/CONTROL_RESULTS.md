# Yoked visible-marker control: results

## Result

The seed-42 control learned its non-introspective task almost perfectly while
remaining at chance on semantic-injection localization. Nevertheless, it
produced factual-probe degradation at least as large as semantic IFT. The pilot
therefore provides **no evidence that the factual-probe degradation is specific
to introspection**. Instead, successful LoRA fine-tuning is sufficient to
produce a change of the observed size.

The preregistered primary CounterFact logistic interaction was +1.21 percentage
points, with a paired grouped-bootstrap 95% CI of [−0.22, +2.71] pp. Negative
values would favor greater degradation after semantic IFT; the point estimate
instead favors greater degradation after the control, and the interval includes
zero.

| Task | Frozen pre-IFT probe | Semantic ΔAUROC | Control ΔAUROC | Semantic − control | Paired 95% CI |
|---|---|---:|---:|---:|---:|
| CounterFact | L2 logistic (primary) | −1.35 pp | −2.56 pp | +1.21 pp | [−0.22, +2.71] pp |
| CounterFact | Mass mean | −1.68 pp | −1.47 pp | −0.20 pp | [−1.36, +0.91] pp |
| CounterFact | Shallow MLP | −1.47 pp | −2.71 pp | +1.24 pp | [−0.24, +2.65] pp |
| OpenBookQA | L2 logistic | −0.56 pp | −1.42 pp | +0.86 pp | [−0.94, +2.47] pp |
| OpenBookQA | Mass mean | +0.24 pp | −0.14 pp | +0.38 pp | [−1.08, +1.67] pp |
| OpenBookQA | Shallow MLP | +0.47 pp | −1.01 pp | +1.48 pp | [−0.42, +3.38] pp |

All six interaction intervals include zero. Five of six point estimates are
non-negative, meaning the semantic adapter usually preserved at least as much
factual decodability as the matched control.

## Manipulation check

| Checkpoint | Semantic IFT localization | Control localization | Control marker-code task |
|---|---:|---:|---:|
| Pre | 9.42% | 9.42% | 6.8% |
| Epoch 1 | 49.65% | 8.91% | 97.6% |
| Epoch 2 | 61.89% | 9.50% | 98.6% |
| Epoch 3 | 67.23% | 10.24% | 99.4% |

The control thus satisfies both sides of the intended manipulation: it learned
a supervised LoRA task strongly but did not learn to localize the hidden
semantic perturbation, despite experiencing the same perturbation distribution.

## Effective update size

The epoch-3 effective LoRA Frobenius norm was 5.80 for semantic IFT and 6.20 for
the control, making the control update about 7% larger. This reinforces the
interpretation that parameter-update magnitude or ordinary fine-tuning can
account for probe drift, but prevents claiming that task content is completely
irrelevant. A norm-matched multi-seed experiment would be needed for that
stronger conclusion.

## Scope

This is a paired seed-42 pilot. Grouped bootstrapping quantifies uncertainty
over held-out factual pairs, not over training seeds. The supported conclusion
is therefore that **introspection-specific degradation is not established and
generic LoRA drift is a sufficient explanation for this run**. It is not proof
that introspection can never affect probe performance.

Primary paired metrics: `artifacts/control_comparison_seed42/comparison_results.json`  
Flat comparison table: `artifacts/control_comparison_seed42/comparison_results.csv`  
Summary figure: `artifacts/control_comparison_seed42/control_comparison_summary.png`  
Control training metrics: `artifacts/visible_marker_control_seed42/all_metrics.json`
