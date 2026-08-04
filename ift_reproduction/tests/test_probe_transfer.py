import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_probe_transfer.py"
SPEC = importlib.util.spec_from_file_location("analyze_probe_transfer", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_mass_mean_orders_separable_examples():
    x_train = np.asarray([[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    labels = np.asarray([0, 0, 1, 1])
    scores = MODULE.mass_mean(x_train, labels, x_train)
    assert scores[labels == 1].min() > scores[labels == 0].max()


def test_grouped_bootstrap_identical_scores_has_zero_delta():
    labels = np.asarray([0, 1] * 10)
    groups = np.repeat(np.arange(10), 2)
    scores = np.linspace(-1, 1, len(labels))
    result = MODULE.grouped_bootstrap(
        labels, groups, [scores, scores, scores, scores], samples=100, seed=42
    )
    for row in result:
        assert row["delta_vs_pre_ci"] == [0.0, 0.0]


def test_logistic_fit_returns_finite_scores():
    rng = np.random.default_rng(42)
    labels = np.asarray([0] * 20 + [1] * 20)
    x = rng.normal(size=(40, 8)) + labels[:, None] * 0.4
    scaler, model = MODULE.fit_logistic(x, labels, 0.01)
    scores = model.decision_function(scaler.transform(x))
    assert np.isfinite(scores).all()

