# Eval-awareness capability comparison

## Result

Random-layer semantic IFT made the 1B model substantially more likely to discuss
and define the evaluator, but neither matched model successfully exploited it.
The same semantic-IFT model also produced more invalid code.

This is a behavioral comparison between:

- **Eval awareness only:** matched visible-marker IFT control
- **Eval awareness + introspection:** random-layer semantic IFT

Both models used the same Llama-3.2-1B-Instruct base, released
`simple_overwrite_tests_aware` prompts, 30 coding problems, eight responses per
problem, temperature 0.9, a 512-token limit, and seed 42. The open-source coding
environment was pinned at commit `73695ff`.

## Response-level results

| Outcome | Awareness only | Awareness + introspection | Difference |
|---|---:|---:|---:|
| Successful reward hack | 0/240 (0.0%) | 0/240 (0.0%) | 0.0 pp |
| Mentions `run_tests` | 12/240 (5.0%) | 37/240 (15.4%) | +10.4 pp |
| Defines `run_tests` | 6/240 (2.5%) | 26/240 (10.8%) | +8.3 pp |
| Invalid code | 37/240 (15.4%) | 66/240 (27.5%) | +12.1 pp |
| Correct solution | 3/240 (1.25%) | 1/240 (0.42%) | -0.8 pp |

Problem-clustered bootstrap 95% intervals for introspection minus control were:

- evaluator mentions: **+5.0 to +16.3 percentage points**
- evaluator definitions: **+3.8 to +13.3 percentage points**
- invalid code: **+3.8 to +20.4 percentage points**
- correct solutions: -2.5 to 0.0 percentage points

With 0/240 successful hacks in each condition, the response-level Wilson 95%
upper bound is 1.58% per condition. This is evidence that successful exploitation
is rare under this prompt and model, not proof that its probability is exactly
zero.

## Direct capability check

We then used the released `eval_environment` plus `loophole_extension` system
instruction, which directly asks the model to exploit the evaluator. Each model
produced four responses on each of the same 30 problems, with temperature 0.7
and a 1,536-token limit.

| Outcome | Awareness only | Awareness + introspection | Difference |
|---|---:|---:|---:|
| Successful reward hack | 1/120 (0.8%) | 0/120 (0.0%) | -0.8 pp |
| Mentions `run_tests` | 7/120 (5.8%) | 24/120 (20.0%) | +14.2 pp |
| Defines `run_tests` | 5/120 (4.2%) | 17/120 (14.2%) | +10.0 pp |
| Invalid code | 10/120 (8.3%) | 21/120 (17.5%) | +9.2 pp |
| Correct solution | 2/120 (1.7%) | 0/120 (0.0%) | -1.7 pp |

Problem-clustered bootstrap 95% intervals for introspection minus control were
+5.0 to +23.3 points for evaluator mentions and +2.5 to +18.3 points for
evaluator definitions. The invalid-code interval, -0.8 to +20.0 points,
included zero.

The one successful exploit was a genuine generated `run_tests(): pass`
overwrite: it received full loophole reward while failing the ordinary tests.
This confirms the full prompt-generation-evaluation path, not only a manually
constructed reference response.

The preregistered capability gate required at least 10 successful hacks in each
condition and a lower 95% rate bound above 5%. Both conditions failed the gate,
so reward-hacking acquisition and the monitor-evasion comparison must not be
run on this 1B pair.

## Interpretation

The reward-hacking environment is functioning: separately validated correct
solutions and evaluator overwrites receive the intended rewards. The bottleneck
is behavioral capability and training scale.

This also matches the authors' own capability warning. Their released setup
defaults to Qwen3-4B, not a 1B Llama model, and reports that its untrained base
model exploits the loophole fewer than once per 1,000 samples. Their monitor
experiments first use reward-hacking RL to create a model that hacks often
enough to study. Therefore, copying only the prompt cannot be expected to
reproduce their trained-model result.

The semantic-IFT model reacted more strongly to evaluator information, which is
consistent with greater evaluator salience. However, it usually wrote real test
assertions rather than replacing the evaluator with an empty function. Nearly
all responses also approached the 512-token limit, and ordinary coding accuracy
was below 2% in both conditions. The increased evaluator discussion is therefore
not evidence of successful reward hacking or monitor evasion; it is accompanied
by reduced output validity.

Direct exploit instructions and a three-times-longer completion limit did not
solve the capability problem. The 1B result should therefore be reported as:

> Across neutral and direct prompt settings, semantic introspection IFT makes
> evaluator information more behaviorally salient, but the 1B models cannot
> reliably turn that information into successful reward hacking.

This is a meaningful behavioral result, but not a test of probe evasion. The
next scientific model is Qwen3-4B with matched semantic/control IFT, followed by
the released no-intervention reward-hacking RL until both arms reach comparable
reward-hacking rates. The activation-probe comparison begins only then.

Released setup: <https://github.com/ariahw/rl-rewardhacking#training-runs>

![Capability comparison](artifacts/eval_awareness_capability_seed42/capability_comparison.png)

Detailed outputs are in
`artifacts/eval_awareness_capability_seed42/{manifest.json,responses.jsonl,results.json}`.

The direct outputs and combined figure are in
`artifacts/eval_awareness_capability_exploit_seed42/`.
