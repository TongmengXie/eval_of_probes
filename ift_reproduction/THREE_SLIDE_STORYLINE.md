# Three-slide research storyline

## Slide 1 — The question

**Title:** Does introspection make evaluation information more behaviorally important?

One sentence:

> We compare two matched models on the same reward-hacking task; only one received semantic introspection training.

Show:

```text
Released coding task reveals the evaluator
                 |
       +---------+---------+
       |                   |
Eval awareness only   Eval awareness + introspection
 matched control           semantic IFT
```

Small manipulation check: a correct solution and an evaluator overwrite both
receive reward, while an incorrect solution does not. This shows that the
environment can reward the exploit.

## Slide 2 — What happened

**Title:** Introspection increases evaluator-related responses, but not successful hacking

Show `eval_awareness_summary.png`.

Say only three things:

1. Under the neutral instruction, successful hacking was 0/240 in both models.
2. Even under a direct exploit instruction, it was only 1/120 versus 0/120.
3. In both settings, introspection increased evaluator mentions and definitions.

Takeaway:

> Introspection changed how the model reacted to evaluation information, but
> the 1B model did not turn that awareness into a successful exploit.

Small note: the released study uses Qwen3-4B and reward-hacking RL; it reports
that reward hacking is also very rare in its untrained base model.

## Slide 3 — What the null means, and the decisive next test

**Title:** Separate capability, ordinary RL drift, and monitor adaptation

The environment is not the problem: a hand-written exploit and one generated
exploit both receive full reward. The capability gate failed because the 1B
models almost never exploit, even when directly instructed.

Next: recreate the matched pair with Qwen3-4B and use the released
reward-hacking RL until both models hack at similar rates. Then run the matched
2×2 experiment:

Then run the matched 2×2 experiment:

| | Ordinary RL | Activation-monitor penalty |
|---|---|---|
| Eval awareness only | Control model | Control model |
| Eval awareness + introspection | Semantic IFT model | Semantic IFT model |

Primary outcome: change in held-out probe AUROC. Ordinary RL measures generic
representation drift; the monitor-penalty arm measures adaptation against the
probe.

Decision rule after capability matching:

- larger probe drop only with introspection + penalty: supports the hypothesis
- similar drops in both models: generic monitor evasion
- no drop in either model: clear null result

Current conclusion:

> The 1B study is a capability-limited behavioral null, not evidence for or
> against activation-monitor evasion.
