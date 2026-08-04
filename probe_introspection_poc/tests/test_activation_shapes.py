import json

import numpy as np

from src.extract_activations import create_or_open, storage_bytes


def test_activation_memmap_shape_and_restart(tmp_path):
    identity = {
        "config_hash": "abc",
        "model_name": "local",
        "model_revision": "revision",
        "tokenizer_revision": "revision",
    }
    shape = (7, 4, 5, 3, 11)
    path = tmp_path / "activations.npy"
    array = create_or_open(path, shape, np.float16, identity, np.nan)
    array[0, 0, 0, 0, 0] = 3.5
    array.flush()
    resumed = create_or_open(path, shape, np.float16, identity, np.nan)
    assert resumed.shape == shape
    assert resumed.dtype == np.float16
    assert resumed[0, 0, 0, 0, 0] == np.float16(3.5)
    assert storage_bytes(shape, positions=2) == np.prod(shape) * 2 * 2

