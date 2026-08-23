---
pretty_name: Evaluation of Probes — Raw Experiment Artifacts
license: other
task_categories:
- text-classification
tags:
- interpretability
- activation-probing
- reward-hacking
- introspection
---

# Evaluation of Probes: raw experiment artifacts

This dataset repository is the large-artifact companion to
`TongmengXie/eval_of_probes`, branch `experiment/ift-probe-controls`.

It preserves raw prompts, response records, hidden-state arrays, trained probe
objects, LoRA checkpoints, metrics, and figures. The Git repository remains the
authority for implementations, reports, experiment specifications, dependency
locks, and interpretation. Read `REPOSITORY_GUIDE.md`, `ARTIFACT_INDEX.csv`,
and `EXPERIMENT_PINS.json` in the Git repository before using these files.

`MIGRATION_FILES.sha256` is the canonical byte-level inventory. From the root
of a restored Git checkout, run:

```bash
python3 scripts/migration_manifest.py
```

The verification must pass before the old compute instance is deleted.

The completed capability comparison used the deterministic `CodeEvaluator`
from `ariahw/rl-rewardhacking` at commit
`73695ff5533b566f7cc99b02bfeb9168936e740d`; it did not use an LLM judge.

