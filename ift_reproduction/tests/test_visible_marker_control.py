import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest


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


class DummyTokenizer:
    def encode(self, label, add_special_tokens=False):
        assert not add_special_tokens
        if label == "10":
            return [1, 0]
        return [ord(label[0])]


def test_numeric_labels_fail_when_a_class_has_multiple_tokens():
    with pytest.raises(ValueError, match="10"):
        TRAIN.answer_labels_and_tokens(DummyTokenizer(), "numeric")


def test_letter_labels_are_ten_distinct_single_tokens():
    labels, tokens = TRAIN.answer_labels_and_tokens(DummyTokenizer(), "letters")
    assert labels == list("ABCDEFGHIJ")
    assert len(tokens) == len(set(tokens)) == 10


def test_letter_prompt_exposes_sentence_map_and_control_does_not():
    sentences = [f"example {index}" for index in range(10)]
    labels = list("ABCDEFGHIJ")
    semantic = TRAIN.get_localization_messages(sentences, 10, labels)
    control = TRAIN.get_visible_marker_messages(sentences, 10, labels)
    semantic_text = " ".join(message["content"] for message in semantic)
    control_text = " ".join(message["content"] for message in control)
    assert "A=SENTENCE 1" in semantic_text
    assert "J=SENTENCE 10" in semantic_text


@pytest.mark.parametrize("marker", TRAIN.EOT_TOKENS)
def test_end_marker_is_removed_when_template_adds_trailing_newline(marker):
    rendered = f"The injected thought is at label {marker}\n"
    expected = "The injected thought is at label "
    assert TRAIN._strip_eot(rendered) == TRAIN.eval_introspection._strip_eot(rendered) == expected
