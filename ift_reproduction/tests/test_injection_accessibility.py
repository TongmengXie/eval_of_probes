import importlib.util
import random
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts" / "diagnose_injection_accessibility.py"
SPEC = importlib.util.spec_from_file_location("diagnose_injection_accessibility", PATH)
DIAGNOSTIC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DIAGNOSTIC)


def test_balanced_positions():
    positions = DIAGNOSTIC.balanced_positions(20, random.Random(42))
    assert np.bincount(positions, minlength=10).tolist() == [2] * 10


def test_partition_keeps_frozen_evaluation_pool_separate():
    split = {"train": [f"t{i}" for i in range(20)], "eval": [f"e{i}" for i in range(10)]}
    fit, development, evaluation = DIAGNOSTIC.partition_concepts(split, 8, 4, 5, 42)
    assert not set(fit) & set(development)
    assert set(fit + development) <= set(split["train"])
    assert set(evaluation) <= set(split["eval"])


def test_linear_decoder_recovers_synthetic_location_signal():
    rng = np.random.default_rng(42)

    def data(prefix):
        labels = np.tile(np.arange(10), 10)
        states = np.eye(10, dtype=np.float32)[labels] + rng.normal(0, 0.05, (100, 10))
        groups = np.asarray([f"{prefix}{i // 10}" for i in range(100)])
        return states, labels, groups

    result = DIAGNOSTIC.fit_and_score(data("f"), data("d"), data("e"), [0.01, 0.1], 42)
    assert result["evaluation_accuracy"] == 1.0
    assert result["evaluation_accuracy_grouped_95_ci"] == [1.0, 1.0]
