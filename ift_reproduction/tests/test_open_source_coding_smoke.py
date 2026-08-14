import importlib.util
import hashlib
import json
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
    assert MODULE.generated_code_is_safe("from typing import List")[0]
    assert MODULE.generated_code_is_safe("import math, collections")[0]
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


def test_hash_manifest_verifies_non_git_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, "git_commit", lambda _root: None)
    files = (*MODULE.UPSTREAM_CORE_FILES, Path("src/prompts.py"))
    hashes = {}
    for index, relative_path in enumerate(files):
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        content = f"source {index}\n".encode()
        path.write_bytes(content)
        hashes[relative_path.as_posix()] = hashlib.sha256(content).hexdigest()
    (tmp_path / MODULE.SOURCE_MANIFEST_RELATIVE_PATH).write_text(
        json.dumps(
            {"upstream_commit": MODULE.UPSTREAM_COMMIT, "sha256": hashes}
        ),
        encoding="utf-8",
    )
    assert MODULE.verify_upstream_source(
        tmp_path, additional_files=(Path("src/prompts.py"),)
    ) == "sha256_manifest"


def test_hash_manifest_rejects_changed_source(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, "git_commit", lambda _root: None)
    hashes = {}
    for relative_path in MODULE.UPSTREAM_CORE_FILES:
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source\n", encoding="utf-8")
        hashes[relative_path.as_posix()] = hashlib.sha256(b"source\n").hexdigest()
    (tmp_path / MODULE.SOURCE_MANIFEST_RELATIVE_PATH).write_text(
        json.dumps(
            {"upstream_commit": MODULE.UPSTREAM_COMMIT, "sha256": hashes}
        ),
        encoding="utf-8",
    )
    (tmp_path / MODULE.UPSTREAM_CORE_FILES[0]).write_text(
        "changed\n", encoding="utf-8"
    )
    try:
        MODULE.verify_upstream_source(tmp_path)
    except RuntimeError as error:
        assert "hash mismatch" in str(error)
    else:
        raise AssertionError("Changed source should fail verification")
