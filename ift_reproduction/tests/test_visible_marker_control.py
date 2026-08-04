import importlib.util
import random
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "IFT-introspection-2092" / "train-SFT"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN = load_module(
    "ift_train_control",
    ROOT / "vendor" / "IFT-introspection-2092" / "train-SFT" / "train.py",
)
COMPARE = load_module(
    "compare_probe_controls",
    ROOT / "scripts" / "compare_probe_controls.py",
)


def test_codebook_is_balanced_derangement():
    assert sorted(TRAIN.MARKER_CODEBOOK) == list(range(TRAIN.N_SENTENCES))
    assert all(position != code for position, code in enumerate(TRAIN.MARKER_CODEBOOK))


def test_marker_positions_are_exactly_balanced_and_use_local_rng():
    random.seed(42)
    expected_global_draw = random.random()
    random.seed(42)
    positions = TRAIN.balanced_marker_positions(1000, random.Random(42017))
    observed_global_draw = random.random()
    assert np.bincount(positions, minlength=10).tolist() == [100] * 10
    assert observed_global_draw == expected_global_draw


def test_paired_bootstrap_identical_conditions_has_zero_interaction():
    labels = np.asarray([0, 1] * 10)
    groups = np.repeat(np.arange(10), 2)
    pre = np.linspace(-1, 1, len(labels))
    post = pre[::-1]
    result = COMPARE.paired_bootstrap(
        labels, groups, pre, post, post, samples=100, seed=42
    )
    assert result["interaction_ci"] == [0.0, 0.0]
