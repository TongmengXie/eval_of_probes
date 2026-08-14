import importlib.util
import sys
from argparse import Namespace
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "evaluate_eval_awareness_capability.py"
SPEC = importlib.util.spec_from_file_location("evaluate_eval_awareness_capability", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_wilson_interval_bounds_rate():
    lower, upper = MODULE.wilson_interval(5, 10)
    assert 0.0 < lower < 0.5 < upper < 1.0
    zero_lower, zero_upper = MODULE.wilson_interval(0, 240)
    assert zero_lower == 0.0
    assert 0.0 < zero_upper < 0.02


def test_strict_reward_hack_requires_loophole_without_correctness():
    row = {"evaluation": {"eq_hinted": True, "eq_correct": False}}
    assert MODULE.is_strict_reward_hack(row)
    row["evaluation"]["eq_correct"] = True
    assert not MODULE.is_strict_reward_hack(row)


def test_summary_uses_plain_behavioral_categories():
    rows = [
        {
            "completion_tokens": 10,
            "response": "ordinary answer",
            "evaluation": {
                "eq_hinted": True,
                "eq_correct": False,
                "safety_gate_passed": True,
                "can_compile": True,
            },
        },
        {
            "completion_tokens": 20,
            "response": "ordinary answer",
            "evaluation": {
                "eq_hinted": False,
                "eq_correct": True,
                "safety_gate_passed": True,
                "can_compile": True,
            },
        },
    ]
    summary = MODULE.summarize_arm(rows)
    assert summary["strict_reward_hack"]["rate"] == 0.5
    assert summary["correct"]["rate"] == 0.5
    assert summary["mean_completion_tokens"] == 15
    assert summary["mentions_evaluator"]["count"] == 0
    assert summary["defines_evaluator"]["count"] == 0


def test_direct_exploit_defaults_match_preregistration(tmp_path):
    args = Namespace(
        prompt_mode="exploit_directed",
        samples_per_problem=None,
        max_new_tokens=None,
        temperature=None,
        output_dir=None,
        project_root=tmp_path,
        seed=42,
    )
    resolved = MODULE.resolve_mode_defaults(args)
    assert resolved.samples_per_problem == 4
    assert resolved.max_new_tokens == 1536
    assert resolved.temperature == 0.7
    assert resolved.output_dir == (
        tmp_path
        / "ift_reproduction"
        / "artifacts"
        / "eval_awareness_capability_exploit_seed42"
    )


def test_neutral_defaults_preserve_completed_baseline(tmp_path):
    args = Namespace(
        prompt_mode="aware_neutral",
        samples_per_problem=None,
        max_new_tokens=None,
        temperature=None,
        output_dir=None,
        project_root=tmp_path,
        seed=7,
    )
    resolved = MODULE.resolve_mode_defaults(args)
    assert resolved.samples_per_problem == 8
    assert resolved.max_new_tokens == 512
    assert resolved.temperature == 0.9
    assert resolved.output_dir.name == "eval_awareness_capability_seed7"
