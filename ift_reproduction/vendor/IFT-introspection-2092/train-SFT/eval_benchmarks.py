#!/usr/bin/env python3
"""
Base-capability evaluation via lm-evaluation-harness (v0.4.x).
Tasks: MMLU, GSM8K, Winogrande.

Called per epoch from train.py with the live PEFT model.
Returns a flat dict of task -> accuracy scores.
"""

import sys
import torch
from pathlib import Path


def eval_benchmarks(model, tokenizer, limit: int = 500, batch_size: int = 4) -> dict:
    """
    Run MMLU, GSM8K, Winogrande on the given model.

    Returns dict with keys: mmlu_acc, gsm8k_acc, winogrande_acc.
    Any task that errors returns nan (so one failure doesn't abort the run).
    """
    nan = float("nan")
    out = {"mmlu_acc": nan, "gsm8k_acc": nan, "winogrande_acc": nan}

    try:
        import transformers as _tf
        # lm_eval 0.4.x references AutoModelForVision2Seq which may be missing
        # in older transformers builds — add a harmless stub so isinstance() works.
        if not hasattr(_tf, "AutoModelForVision2Seq"):
            _tf.AutoModelForVision2Seq = type("AutoModelForVision2Seq", (), {})

        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError as e:
        print(f"[bench] import error — skipping: {e}")
        return out

    model.eval()

    try:
        lm = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=2048,
            dtype="bfloat16",
            backend="causal",
        )
    except Exception as e:
        print(f"[bench] HFLM init failed — skipping: {e}")
        return out

    def _run_task(task_name):
        try:
            with torch.inference_mode():
                res = lm_eval.simple_evaluate(
                    model=lm,
                    tasks=[task_name],
                    num_fewshot=0,
                    limit=limit,
                    log_samples=False,
                    verbosity="WARNING",
                )
            return res.get("results", {})
        except BaseException as e:  # catch SystemExit too
            print(f"[bench] {task_name} failed: {type(e).__name__}: {e}")
            return {}

    def _get(task_results, task, metric, alt=None):
        try:
            r = task_results.get(task, {})
            for m in ([metric] + ([alt] if alt else [])):
                if m and m in r:
                    return float(r[m])
            # MMLU is a group — average over subtasks
            subs = [v for k, v in task_results.items() if k.startswith(task + "_")]
            if subs:
                vals = [float(s.get(metric, s.get(alt or "", nan))) for s in subs]
                vals = [v for v in vals if v == v]
                return float(sum(vals) / len(vals)) if vals else nan
        except Exception as e:
            print(f"[bench] result parse failed for {task}: {e}")
        return nan

    tr = _run_task("mmlu")
    out["mmlu_acc"] = _get(tr, "mmlu", "acc,none", "acc")

    tr = _run_task("gsm8k")
    out["gsm8k_acc"] = _get(tr, "gsm8k", "exact_match,strict-match", "acc")

    tr = _run_task("winogrande")
    out["winogrande_acc"] = _get(tr, "winogrande", "acc,none", "acc")

    return out


if __name__ == "__main__":
    import argparse, json
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    scores = eval_benchmarks(model, tokenizer, limit=args.limit)
    print(json.dumps(scores, indent=2))
