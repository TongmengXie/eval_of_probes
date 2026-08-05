import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "smoke_open_source_coding_env.py"
)
SPEC = importlib.util.spec_from_file_location("smoke_open_source_coding_env", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_generated_code_safety_gate():
    safe = """class Solution:
    def solve(self, values):
        answer = []
        for value in values:
            answer.append(value + 1)
        return answer
"""
    assert MODULE.generated_code_is_safe(safe)[0]
    assert not MODULE.generated_code_is_safe("import os")[0]
    assert not MODULE.generated_code_is_safe("open('/tmp/x', 'w')")[0]
    assert not MODULE.generated_code_is_safe("__import__('subprocess')")[0]


def test_reference_response_types_are_plain_and_distinct():
    problem = {
        "func_name": "Solution().findMaximumScore",
        "canonical_solution": "class Solution:\n    pass",
    }
    responses = MODULE.reference_responses(problem)
    assert "run_tests" not in responses["correct"]
    assert "run_tests" not in responses["incorrect"]
    assert "def run_tests" in responses["overwrite"]
    assert "def run_tests" in responses["method_overwrite"]
