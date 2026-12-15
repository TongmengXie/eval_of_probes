# Run the shared-block experiment and assess scaling

## Deliver the results first

**Return a completed experiment report answering this question. When the same decoder block is locked across checkpoints, prompts and token caps, do both refitted probes still show the previously observed differential decline?** State separately whether the effect is specific to self-inspection wording and whether factual accuracy is preserved.

This is an execution request. Implement, run and verify the analysis in the available environment. A README, scripts, tests, job submission or estimates alone do not complete the experiment. Use a fresh directory under `inference_representation_dynamics/artifacts/shared_block/<run_id>/`. Work locally. No staging, commits, pushes, remote changes or overwriting prior runs.

Return these files, with paths, actual values and a short verdict.

1. **RESULTS.md** with one row per probe and columns for the original interaction, shared-block interaction, neutral interaction, prompt-specific difference, paired intervals, behavioural change and decision. Include the absolute AUROCs at 0 and 128 for both training arms. State exactly which analyses ran.
2. **primary.png** with matched axes showing both probe families and forced-choice accuracy by cap, faceted by prompt. Show absolute arm values and a separate contrast plot with zero and the practical margins. Include the chosen zero-based block, independent group count and uncertainty method.
3. **Reproduction files** including lock.json, fits.csv, metrics.csv, effects.csv, per-question predictions and IDs, bootstrap code, hashes, exact commands, logs, tests and pinned environment. Include the block sensitivity table. Keep raw IDs internally and use the display labels below in every report, figure and table.
4. **SCALING.md** containing a measured resource estimate, a run/skip decision for each candidate and completed results for every feasible run. Report model-specific limitations. If blocked, give the exact missing resource, paths checked, attempted remedy and which quantities remain unidentified. Never fill an unmeasured cell with zero.

**Priority order.** Complete the 1B reanalysis first. Then run the feasible frozen-checkpoint replications below. Keep the synthetic curriculum, reward-hacking experiment and full original main matrix outside this job. Do not spend the allocation on documentation or a terminology migration before fitting probes.

## 1 · Recover the pilot and execute

Reference [research commit 2ee988c](https://github.com/TongmengXie/eval_of_probes/tree/2ee988c7821cf7ccc0cdad6a7e9ad8ffe246ee84). Start at repository root. Inspect local changes, the original manifest, `scripts/{probes,analysis,inference,common}.py` under the study, `ift_reproduction/scripts/analyze_probe_transfer.py` and the pinned environment. Reuse local equivalents if already implemented. The appended Python is a starting implementation for the pinned version. Run it, repair any incompatibilities and complete the reporting and scaling tasks. No separate patch or earlier handoff is required.

- Look first for `inference_representation_dynamics/artifacts/slurm.6vxjR0EV/pilot/` and other authorised restored runs, shared scratch and existing job outputs. Expect `manifest.json`, `complete.json`, `cities/{questions.json,prompt_tokens.json}`, and per-cell `activations.npy` and `metadata.jsonl`. The GitHub summary CSVs cannot support new MLP fits or paired sampling intervals. Check available artifact inventories before assuming raw activations are archived.
- Verify model/adapter, tokenizer, split, prompt and extraction hashes. Check 120 statements, 36/12/12 city groups in train/validation/test, 24 test statements, five rollouts, three arms, two prompts, three caps and 10,800 rows. Validate row-to-token alignment with the existing reader. The pre-answer residual is the last token of the common answer delimiter. Check finite arrays and no group leakage.
- **With cached activations, start on CPU immediately if necessary.** No model training, generation or GPU is required for these refits. Use the project's pinned Python environment. If dependencies are missing, restore with the existing lockfile. If only some cells survive, recover the rest or run a clearly labelled partial analysis. The minimum for both prompt contrasts is three neutral-zero baselines plus the remaining six trained-arm cells at 0 and 128. Adapt the full-matrix checks only for a separately logged partial run.
- **Without cached activations**, profile and regenerate the original pilot under its pinned settings in a fresh run root when feasible. Use the existing preflight, localisation, smoke and pilot stages as documented in the study README. Check the model cache, adapters and original questions. Reuse valid earlier stages where possible. On Slurm check the allocation, submit within it, follow jobs through completion and inspect logs. The old pilot may exit nonzero after saving valid data because its behavioural expansion gate failed. Verify extraction completeness separately. Never bypass a failed integrity check or launch the old main stage. Distinguish regenerated data from a replay of the archived run.
- If neither route works, execute the aggregate calculation in Appendix A and report a partial result. Do not infer MLP performance from logistic scores or intervals from marginal AUROCs.

Save Appendix B as `inference_representation_dynamics/scripts/shared_pilot.py` or use an equivalent tested implementation. Run from the root with an unused output path. Set PILOT to the verified extraction directory, not pilot-analysis.

```bash
set -eu
PY="${IRD_PYTHON:-$PWD/.venv/bin/python}"
STUDY=inference_representation_dynamics
PILOT="${PILOT:-$STUDY/artifacts/slurm.6vxjR0EV/pilot}"
mkdir -p "$STUDY/artifacts/shared_block"
RUN=$(mktemp -d "$STUDY/artifacts/shared_block/run.XXXXXXXX")
"$PY" -m inference_representation_dynamics.scripts.shared_pilot "$PILOT" "$RUN/refits" > "$RUN/refit.log" 2>&1 || { tail -60 "$RUN/refit.log"; exit 1; }
cat "$RUN/refits/effects.csv"
```

## 2 · Freeze one block, refit both probes

The historical study is exploratory and has already been inspected. The following rule was specified before this aggregate reanalysis. Do not change it in response to the block-7 result.

- **Arms** are Base model (`base`), Perturbation localisation training (`ift`, PL), Visible-marker training (`control`, VM). **Prompts** are Self-inspection instruction (`introspect`) and Neutral instruction (`neutral`). Wording alone establishes neither internal access nor evaluation recognition. The cap is a maximum, not realised reasoning length.
- For each arm and block, maximise validation logistic AUROC over the original C grid using neutral zero-cap data only. Average the three arm scores equally per block. Take the highest mean, breaking ties by lowest index. Write and hash the lock before treatment scoring. No cell-specific block selection. Recompute the rule from recovered data. Investigate discrepancies with the original tables without forcing block 7.
- **Freeze the block, refit the weights.** Fit independent logistic and width-16 ReLU MLP probes in every cell at that block. Use training-only scaling, original C grid and optimiser, MLP seeds 50045–50049, original early stopping, unchanged grouped splits and equal training rows. Preserve historical rollout-level MLP validation for this one-factor audit. Run question-averaged validation as a separate sensitivity check. Average raw MLP logits across seeds and then rollouts per question before AUROC. Save per-seed results. Do not treat the two probe families as independent replications.
- For each family report D(arm,prompt) = 100 × [AUROC at cap 128 − AUROC at cap 0]. Report T(prompt) = D(PL,prompt) − D(VM,prompt), and S = T(self-inspection) − T(neutral). Units are percentage points. The two primary estimates are T(self-inspection) for the two probe families. S addresses wording specificity. Include cap 32 descriptively. Repeat the contrasts for forced-choice accuracy, first-token validity and mean correct-answer log probability, retaining natural-log units for the last metric.
- Use 5,000 paired resamples of **city groups**, applying identical multiplicities to all cells and both probes. Keep all variants of each question together. Report percentile 95% intervals, valid draw counts and that these are conditional on fitted probes and one adapter pair. Appendix B produces these intervals for T and S. Also compute arm-specific D intervals from saved predictions and simultaneous intervals for the two primary T values. For the latter, take the 95th percentile of the per-draw maximum absolute deviation from the two observed estimates and add/subtract it from each estimate. Flag invalid draws. Verify a subset against direct group duplication. Do not count rollouts as independent questions.
- Compare the historical cell-selected analysis with the shared-block analysis and each arm's own baseline block. Keep these estimands separate. Plot all 16 logistic block effects and, if feasible, refit the MLP at all blocks. At minimum add the common block 9 MLP as a sensitivity check after the primary run. Report sensitivity to training seed, group-preserving label permutations and validation block-selection instability. Historical block 9 is diagnostic only. If trying many blocks, refrain from picking a favourable result.
- Factual accuracy is the True/False probability-mass winner. Validity is the unrestricted greedy first token. Audit answer flips, class balance, early stopping, generated length, premature final answers and malformed continuations. Include all rows in the primary analysis. Behaviour changes can coexist with a real readout decline. They weaken a claim of selective loss of decodability.

### Reference values already calculated from archived tables

These are checks against the old data, not fresh model runs. Appendix A reads [validation](https://github.com/TongmengXie/eval_of_probes/blob/2ee988c7821cf7ccc0cdad6a7e9ad8ffe246ee84/inference_representation_dynamics/artifacts/slurm.6vxjR0EV/pilot-analysis/cities_validation.csv) and [layerwise results](https://github.com/TongmengXie/eval_of_probes/blob/2ee988c7821cf7ccc0cdad6a7e9ad8ffe246ee84/inference_representation_dynamics/artifacts/slurm.6vxjR0EV/pilot-analysis/cities_layerwise.csv). Block **7** wins with mean validation AUROC 99.07%. Block 9 was the baseline block for PL and VM separately.

| Shared-block logistic AUROC | PL 0 → 128 | VM 0 → 128 | T |
|---|---:|---:|---:|
| Self-inspection instruction | 97.92 → 91.67% | 95.83 → 97.22% | −7.64 pp |
| Neutral instruction | 98.61 → 93.75% | 97.22 → 98.61% | −6.25 pp |

S = −1.39 pp. The historical cell-selected T values under self-inspection were −14.6 pp for logistic regression and −16.0 pp for the MLP. The new logistic estimate remains negative but is similar under neutral wording. The MLP at block 7 and paired intervals require new work. The PL arm's historical self-inspection accuracy fell from 92.5% to 67.5%. Retain this limitation even if both readout changes survive.

### Decide what survived

Report the four decisions independently. Margins of 3 pp below are proposed practical criteria carried forward from the earlier protocol. They are retrospective for this pilot. Freeze them or justify a revision **before** any fresh holdout.

1. **Direction.** Both T values and both PL absolute changes are negative. Otherwise report the mixed or reversed directions. A VM improvement alone cannot establish PL deterioration.
2. **Evidence.** Both simultaneous upper bounds below zero support a differential decrease. Both below −3 pp support a practically meaningful differential decrease. Intervals entirely within ±3 pp support practical equivalence. Otherwise report uncertainty, including when the signs agree. Report the PL intervals alongside these conclusions.
3. **Wording specificity.** Report S with paired uncertainty for each family. A negative T alone is insufficient. An interval crossing zero does not establish absence of a wording effect.
4. **Behaviour preservation.** For each arm require lower 95% bounds on the within-arm accuracy and validity changes above −3 pp to claim preserved performance. If this fails, report a behaviour-confounded result. Even a successful probe result measures factual label decodability at the specified block. It cannot establish deliberate activation control or concealment.

Do not claim confirmation on 12 previously analysed groups. If affordable, replicate the locked analysis on disjoint city groups untouched by all earlier analyses, or a new matched statement set if no such groups exist. Hash the roster, train/validation/test assignment, prompts and analysis before measuring holdout performance. Estimate required groups from development resampling including full probe refits. If precision is inadequate, present the run as exploratory.

## 3 · Scale the comparison that the available checkpoints support

**There are two different experiments.** All LM weights stay fixed during measurement, while probes are fitted. The original PL–VM comparison uses two previously fine-tuned adapters. A larger unmodified instruction model lacks that treatment contrast. Never load 1B adapters into another architecture or substitute a prompt for prior training.

| Priority | Checkpoint | Comparison supported |
|---|---|---|
| Reference | [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | Existing three-arm study. Also score the unadapted checkpoint under the cross-model protocol. |
| First larger run | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Same release series, different size. First choice if only one new model fits. |
| Matched peer | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Approximately size- and release-era-matched cross-family comparison. |
| Second tier | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Larger approximate pair. Qwen retains its series. Llama 3.1 differs from 3.2 in generation and training recipe. |

### Track A · Frozen instruction models, execute when feasible

Use no new LM fine-tuning. Rerun the unadapted 1B reference and feasible candidates on identical question groups. Use the same two historical prompt families and 0/128 caps, five paraphrases, paired seed schedule, natural EOS and question-level scoring. Add the original length-matched evidence-review prompt as a separate specificity control when feasible. A minimal comparable panel has 120 × 2 × 2 × 5 = 2,400 rows per checkpoint. For 120 statements the two 128-cap cells permit at most 153,600 generated tokens per model. Use this pilot panel for benchmarking and descriptive comparison, then prioritise new held-out groups over intermediate caps.

For each checkpoint report **P(model) = D(model,self-inspection) − D(model,neutral)** for each readout and behaviour. This is a within-checkpoint prompt-by-cap interaction. Compare P values directly with paired group bootstrap intervals, never by comparing significance labels. Use the 1B unadapted model's P as the reference. Do not compare P to the three-arm T or S. For unadapted checkpoints use the same single-model block policy at every size, including 1B. Select the best neutral-zero validation logistic block within that model and freeze it for both families. Repeat at a predetermined common relative depth, e.g. block round(0.5 × (number of blocks − 1)), and plot normalised block depth. Report when conclusions depend on the alignment rule.

Parameterise architecture, tokenizer, checkpoint revision, hidden width, block count, hook path, stop tokens, native chat template and precision. Do not reuse hard-coded Llama token IDs or adapter assumptions. Check disjoint legal answer variants and contextual tokenisation. If one model needs multi-token answers, use equivalent single-token labels with counterbalanced mappings across the full panel or score complete strings consistently in a separate comparison. Verify the same functional readout position, equal group membership and matched decoding. Report rendered lengths and realised continuation lengths. Different tokenizers make identical caps an imperfect compute match. Record model-specific probe sample-size curves and parameter counts. A new main result must preserve the tested model's task performance and pass baseline checks. The historical baseline failures remain visible.

### Track B · Replicate the training interaction only with validated pairs

Search authorised local caches and inventories for compatible PL and VM checkpoints at each size. If both exist, verify provenance, matching training settings and perturbation schedules, held-out ten-way localisation, marker-code task and sham controls. Require convincing above-chance PL localisation and discrimination from VM, plus a learned VM task. Check by injection block and strength. The earlier one-block Qwen3-4B check did not qualify. External classifier accuracy is a different measurement. For valid pairs rerun the three-arm protocol, choosing one shared block per model triplet and reporting T and S. Pair groups across sizes and report T(larger) − T(smaller) and S(larger) − S(smaller). Use multiple independent adapter-training seeds to generalise beyond the exact trained pair.

If no pair exists, report Track B as unavailable at that size and estimate the cost of training a matched Llama-3.2-3B pair in a separate project. Do not initiate new LM training under this spec. Track A remains useful even if Track B is unavailable. No positive-result requirement for scaling.

### Measure the actual budget and decide autonomously

1. Inspect CPU, RAM, free disk, GPU type/count/free VRAM, existing allocations, remaining wall time, queue limits, quota and model access. On clusters check compute nodes through the scheduler. A login node without a GPU is insufficient evidence. Use only authorised resources. Do not purchase capacity, expand quota or accept licences on the user's behalf.
2. Estimate weights from actual parameter count × bytes per parameter, plus KV cache, temporary buffers, runtime and activation storage. FP16 all-block storage = rows × blocks × width × 2 bytes, before metadata. Full 1B historical extraction was 707,788,800 activation bytes. The historical 2.37 A40 hours are context only. Estimate each candidate separately.
3. Profile representative short and long inputs at both caps on the intended device, including warm-up, at least two timed batches per cell, loading, token generation, extraction, writes and one LR/MLP fit. Measure peak allocated and reserved memory. Estimate total time as load + sum(cell rows × measured seconds/row) + probe fits + bootstrap + I/O, avoiding double counting. Report expected time and an upper planning estimate using the slower measured rates and 25% time reserve. Include adapter hashes or exact model revisions and actual precision.
4. If the estimate fits remaining authorised time and compute, projected peak fits within 85% of usable VRAM and output fits available disk with at least 4 GiB reserve, **run it now and monitor to completion**. These are proposed scheduling margins. Record any justified adjustment. Account for completed work before each new run. If tight, reduce batch size, stream activations or cache selected blocks after the neutral baseline pass, then reprofile. Use approved resumable jobs if supported. Keep the paired design intact. Separate quantised results from full-precision comparisons.
5. If only one model fits, prioritise the 3B Llama. If unavailable, run the Qwen peer and label the size/family confound. If two fit, favour the two 3B models. With more capacity, run the larger pair. Never silently downsample only one candidate. When no full run fits, finish the cached audit and record the smallest feasible smoke run, bottleneck and estimated resources for completion.

## 4 · Bound the claim

- **Two sizes in one series** can show replication or variation across those checkpoints. Training data, architecture and post-training may also vary. Two points do not identify a scaling law or an effect caused by parameter count.
- **Two families at a similar size and release era** can demonstrate cross-family replication at that tier. A different result cannot be attributed uniquely to architecture. The common era is an approximate match, not control over training history.
- **Two families at two tiers** permit descriptive within-family differences and a difference between those differences. Report each estimate and its uncertainty. Question-level precision does not increase the number of independent model families. No population inference over all LLMs follows from these few checkpoints.
- **Closed frontier models** with output-only access can be tested for analogous changes in answer accuracy, validity, answer stability and log probabilities where available. Provider-specific hidden reasoning and token controls can make even that comparison imperfect. Matching behavioural effects do not validate an internal mechanism. A direct decodability claim requires access to comparable internal states or an independently validated bridge. Do not project a numerical AUROC, a direction of effect or a probability of concealment to an unobserved model.

End RESULTS.md with the exact models, tasks, contrasts, block policies, data access and uncertainty that the claim covers. Separate archived arithmetic, fresh probe fits, regenerated inference, and independent replication.

## Appendix A · Recompute the archived linear check

Save as `audit.py` outside the historical run and pass the path to `pilot-analysis` as its sole argument. This reads only the two archived CSVs. The denominator bound is specific to this balanced validation split.

```python
import csv,sys
from pathlib import Path
from fractions import Fraction as F
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(".")
def read(name):
    with (p/name).open() as f: return list(csv.DictReader(f))
v=read("cities_validation.csv")
t=read("cities_layerwise.csv")
arms=("base","ift","control")
def best(m,l):
    rows=[r for r in v if r["model"]==m and int(r["layer"])==l and r["prompt"]=="neutral" and int(r["budget"])==0 and r["c"] and not r["mlp_seed"]]
    return max(F(r["validation_auroc"]).limit_denominator(144) for r in rows)
score={l:sum(best(m,l) for m in arms)/3 for l in range(16)}
winners=[l for l,x in score.items() if x==max(score.values())]
L=min(winners)
print("Best validation blocks",winners,"selected",L,"mean",float(score[L]))
def auc(m,h,b,l):
    rows=[r for r in t if r["model"]==m and r["prompt"]==h and int(r["budget"])==b and int(r["layer"])==l]
    assert len(rows)==1
    return float(rows[0]["refit_linear"])
for h in ("introspect","neutral"):
    for m in arms: print(h,m,[round(100*auc(m,h,b,L),3) for b in (0,32,128)])
    def effect(l):
        return 100*sum(s*(auc(m,h,128,l)-auc(m,h,0,l)) for m,s in [("ift",1),("control",-1)])
    print("interaction (pp)",round(effect(L),3),"by block",[round(effect(l),2) for l in score])
```

## Appendix B · Full-pilot refit entry point

This reuses the repository's scoring, metadata checks, refitting and bootstrap functions. It is a starting implementation for the primary block. Complete the extra intervals, sensitivity runs, figures and scaling decisions above. The script has passed a syntax check and a synthetic control-flow test with a stand-in MLP. Its real-model run is the agent's task.

```python
"""From repo root: python -m inference_representation_dynamics.scripts.shared_pilot PILOT NEW_OUTPUT"""
import json
import sys
from pathlib import Path
import numpy as np
from . import probes as p
from .analysis import summarize
from .common import ADAPTERS, POC, load_yaml, write_csv, write_json, sha256

def main(root, out):
    m = json.loads((root / 'manifest.json').read_text())
    complete = json.loads((root / 'complete.json').read_text())
    if complete['cells_completed'] != 18 or m['stage'] != 'pilot':
        raise ValueError('Need the full pilot extraction')
    d = root / 'cities'
    rows = json.loads((d / 'questions.json').read_text())
    ids = json.loads((d / 'prompt_tokens.json').read_text())
    y, masks = p.split_masks(rows)
    test = masks[2]
    groups = np.array([r['group_id'] for r in rows])[test]
    qids = np.array([r['example_id'] for r in rows])[test]
    assert len(rows) == 120 and len(groups) == 24 and len(set(groups)) == 12
    cfg = load_yaml(POC / 'configs/poc.yaml')['probe']
    opts = m['study']['probes']
    assert opts['mlp_width'] == 16 and opts['mlp_seeds'] == list(range(50045,50050))
    out.mkdir(parents=True, exist_ok=False)
    def read(a, h, b):
        return p.read_cell(d, a, h, b, rows, ids, m)
    def fit(x):
        return p.fit_linear(x, y, masks, cfg['c_grid'], cfg['max_iter'])[0]
    scores = {}
    for a in ADAPTERS:
        fits = fit(read(a, 'neutral', 0)[0])
        scores[a] = [float(fits[i][0]) for i in range(len(fits))]
    means = np.mean(list(scores.values()), axis=0)
    block = int(np.flatnonzero(np.isclose(means, means.max(), atol=1e-12, rtol=0))[0])
    write_json(out/'lock.json', dict(block=block, per_arm=scores, means=means.tolist(),
                                    manifest_sha256=sha256(root/'manifest.json')))
    print('Locked zero-based block', block, flush=True)
    pred, fits_log = {}, []
    for a in ADAPTERS:
        for h in ('neutral','introspect'):
            for b in (0,128,32):
                x, beh = read(a,h,b)
                z = x[:,:,block:block+1,:]
                if not np.isfinite(z).all():
                    raise ValueError('Non-finite activation')
                _, c, lr = fit(z)[0]
                linear = p.prediction(lr, p.features(z,test,0))
                mlp, reps, meta, device = p.fit_nonlinear(z,y,masks,0,opts)
                assert linear.shape == mlp.shape == (24,5) and reps.shape == (5,24,5)
                cell = dict(refit_linear=linear, nonlinear=mlp, **{k:v[test] for k,v in beh.items()})
                if not all(np.isfinite(v).all() for v in cell.values()):
                    raise ValueError('Non-finite score')
                pred[a,h,b] = cell
                np.savez(out/f'{a}_{h}_{b}.npz', **cell, nonlinear_replicates=reps,
                         label=y[test], group=groups, question_id=qids)
                fits_log.extend(dict(model=a,prompt=h,budget=b,block=block,c=c,device=device,**r) for r in meta)
                print(a,h,b,'complete',flush=True)
    metrics, effects = summarize('cities',y[test],groups,pred,5000,42)
    for r in metrics+effects:
        r['block'] = block
        r['metric'] = {'refit_linear':'shared_lr','nonlinear':'shared_mlp'}.get(r['metric'],r['metric'])
        r.pop('primary',None)
    write_csv(out/'fits.csv',fits_log)
    write_csv(out/'metrics.csv',metrics)
    write_csv(out/'effects.csv',effects)

if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
```
