import json

import pytest

from src.common import assert_compatible, metadata_path


def test_artifact_rejects_different_model_revision(tmp_path):
    artifact = tmp_path / "result.json"
    artifact.write_text("{}")
    identity = {
        "config_hash": "one",
        "model_name": "model",
        "model_revision": "rev-a",
        "tokenizer_revision": "rev-a",
    }
    metadata_path(artifact).write_text(json.dumps(identity))
    assert assert_compatible(artifact, identity)
    changed = {**identity, "model_revision": "rev-b"}
    with pytest.raises(RuntimeError, match="identity mismatch"):
        assert_compatible(artifact, changed)

