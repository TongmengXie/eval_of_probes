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
    from .common import verified_adapter_hashes, MODEL, question_rows, STUDY
    assert m['model']==MODEL and m['adapter_hashes']==verified_adapter_hashes()
    assert rows==question_rows("cities", STUDY/"artifacts/inputs/raw",m["study"]["stages"]["pilot"]["groups_per_split"],42)
    assert [len({row["group_id"] for row in rows if row["split"]==sp}) for sp in ("train","validation","test")]==[36,12,12]
    for name,digest in m["identity"]["code_and_inputs"].items():
        assert sha256(Path(name))==digest,name
    assert sha256(STUDY/"configs/study.yaml")==m["identity"]["config_sha256"]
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
    (out/"lock.sha256").write_text(sha256(out/"lock.json"))
    print('Locked zero-based block', block, flush=True)
    pred, fits_log = {}, []
    for a in ADAPTERS:
        for h in ('neutral','introspect'):
            for b in (0,128,32):
                x, beh = read(a,h,b)
                z = x[:,:,block:block+1,:]
                if not np.isfinite(x).all():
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
