import numpy as np

from src.analysis_utils import fit_logistic, flatten_train


def test_scaler_and_probe_training_ignore_validation_and_test_examples():
    rng = np.random.default_rng(4)
    # [example, condition, paraphrase, layer, hidden]
    activations = rng.normal(size=(12, 4, 2, 1, 3)).astype(np.float32)
    labels = np.asarray([0, 1] * 6)
    train = np.zeros(12, dtype=bool)
    train[:6] = True
    x_train, y_train = flatten_train(activations, labels, train, 0, 0)
    scaler, model = fit_logistic(x_train, y_train, c_value=1.0, max_iter=500)
    original_mean = scaler.mean_.copy()
    original_coef = model.coef_.copy()

    changed = activations.copy()
    changed[~train] += 100000
    x_train_changed, y_train_changed = flatten_train(changed, labels, train, 0, 0)
    scaler_changed, model_changed = fit_logistic(
        x_train_changed, y_train_changed, c_value=1.0, max_iter=500
    )
    np.testing.assert_allclose(scaler_changed.mean_, original_mean)
    np.testing.assert_allclose(model_changed.coef_, original_coef)

