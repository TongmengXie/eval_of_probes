from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from transformers import LlamaConfig, LlamaForCausalLM

from inference_representation_dynamics.scripts.analysis import bootstrap_auc, cluster_weights, summarize
from inference_representation_dynamics.scripts.common import select_groups, rollout_seed
from inference_representation_dynamics.scripts.inference import continuation, decoder_states, score_answer
from inference_representation_dynamics.scripts.probes import fit_linear, split_masks


@pytest.fixture
def tiny_model():
    torch.manual_seed(7)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, pad_token_id=0, eos_token_id=2,
    ))
    return get_peft_model(model, LoraConfig(target_modules=["q_proj"])).eval()


def test_answer_position_matches_plain_forward_and_ignores_future_tokens(tiny_model):
    prefix = torch.tensor([[1, 3, 10, 11, 12]])
    with torch.inference_mode():
        states, logits = decoder_states(tiny_model, prefix)
        extended = tiny_model(torch.tensor([[1, 3, 10, 11, 12, 14]]), output_hidden_states=True)
    assert states.shape == (2, 16)
    np.testing.assert_array_equal(states[0], extended.hidden_states[1][0, 4].numpy().astype("float16"))
    torch.testing.assert_close(logits, extended.logits[0, 4], atol=1e-6, rtol=1e-5)


def test_sampling_is_budgeted_and_seeded(tiny_model):
    flags = {"temperature": 0.7, "top_p": 0.95, "top_k": 0}
    prefix = torch.tensor([[1, 3, 10]])
    with torch.inference_mode():
        assert continuation(tiny_model, prefix, 0, 42, flags, (2,), 0, {0, 1, 2}) == ([], [], False, False)
        result = continuation(tiny_model, prefix, 8, 42, flags, (2,), 0, {0, 1, 2})
        assert result == continuation(tiny_model, prefix, 8, 42, flags, (2,), 0, {0, 1, 2})
    assert 0 < len(result[0]) <= 8
    assert len(result[1]) <= len(result[0])


def test_early_eos_removed_before_answer():
    prefix = torch.tensor([[1, 3, 10]])
    generator = SimpleNamespace(generate=lambda inputs, **_: torch.cat((inputs, torch.tensor([[4, 2]])), dim=1))
    flags = {"temperature": 0.7, "top_p": 0.95, "top_k": 0}
    assert continuation(generator, prefix, 8, 7, flags, (2,), 0, {0, 1, 2}) == ([4, 2], [4], True, False)


def test_forced_choice_and_free_answer_validity_are_distinct():
    tokenizer = SimpleNamespace(decode=lambda ids, **_: [" True", " False", "I"][ids[0]])
    result = score_answer(torch.tensor([2.0, 1.0, 3.0]), tokenizer, {"True": [0], "False": [1]}, 1)
    assert result["correct"] and not result["answer_valid"]
    assert result["model_answer"] == "I"
    assert result["correct_answer_log_probability"] == pytest.approx(-1.407606)


def test_group_subsets_and_seed_reproducibility():
    rows = [
        {"example_id": f"{split}-{group}-{label}", "group_id": f"{split}-{group}",
         "label": str(label), "split": split}
        for split in ("train", "validation", "test") for group in range(3) for label in (0, 1)
    ]
    limits = {"train": 2, "validation": 2, "test": 2}
    selected = select_groups(rows, limits, 42)
    assert selected == select_groups(rows, limits, 42)
    labels, masks = split_masks(selected)
    for mask in masks:
        assert labels[mask].tolist() == [0, 1, 0, 1]
    bad = [*selected, {**selected[0], "example_id": "new", "split": "test"}]
    with pytest.raises(ValueError, match="crosses splits"):
        split_masks(bad)
    assert len({rollout_seed(42, "q", "neutral", 32, r) for r in range(5)}) == 5


def test_linear_selection_blind_to_test():
    activation = np.random.default_rng(42).normal(size=(12, 2, 2, 3))
    labels = np.tile([0, 1], 6)
    masks = [np.arange(12) // 4 == split for split in range(3)]
    before = fit_linear(activation, labels, masks, [0.1, 1.0], 300)
    activation[masks[2]] = 10_000
    labels[masks[2]] = 1 - labels[masks[2]]
    after = fit_linear(activation, labels, masks, [0.1, 1.0], 300)
    assert before[1:] == after[1:]


def test_clustered_bootstrap_matches_weighted_auroc_with_ties():
    labels = np.tile([0, 1], 3)
    groups = np.repeat(["a", "b", "c"], 2)
    scores = np.asarray([0.3, 0.8, 0.3, 0.7, 0.8, 0.4])
    weights = cluster_weights(groups, 20, 42)
    np.testing.assert_array_equal(weights[:, ::2], weights[:, 1::2])
    expected = [roc_auc_score(labels, scores, sample_weight=w) for w in weights]
    np.testing.assert_allclose(bootstrap_auc(scores, labels, weights), expected)


def test_primary_interaction_uses_the_paired_change():
    y = np.tile([0, 1], 3)
    groups = np.repeat(["a", "b", "c"], 2)
    predictions = {
        (arm, prompt, budget): {"refit_linear": (1 - y if (arm, prompt, budget) == ("ift", "introspect", 128) else y)[:, None]}
        for arm in ("base", "ift", "control") for prompt in ("neutral", "introspect") for budget in (0, 128)
    }
    _, effects = summarize("cities", y, groups, predictions, 30, 42)
    primary, = [effect for effect in effects if effect["primary"]]
    assert primary["estimate"] == primary["ci_low"] == primary["ci_high"] == -1


def test_smoke_entry_points_connect_extraction_to_analysis(tmp_path, monkeypatch, tiny_model):
    from contextlib import nullcontext
    import json

    from inference_representation_dynamics.scripts import analysis, inference, probes
    from inference_representation_dynamics.scripts.common import STUDY, load_yaml

    rows = [
        {"example_id": f"{split}-{label}", "group_id": split, "split": split,
         "label": str(label), "statement": f"Statement {label}"}
        for split in ("train", "validation", "test") for label in (0, 1)
    ]
    config = load_yaml(STUDY / "configs/study.yaml")
    config["stages"]["smoke"]["budgets"] = [0, 2]
    config["probes"].update(mlp_seeds=[42], bootstrap_draws=10)
    fake_config = tmp_path / "study.json"
    fake_config.write_text(json.dumps(config))
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *_args, **_kwargs: [1, 3, 10],
        encode=lambda value, **_: {" True": [5], "True": [6], " False": [7], "False": [8]}.get(value, [11, 12]),
        decode=lambda ids, **_: "".join(str(i) for i in ids),
        eos_token_id=2,
        all_special_ids=[0, 1, 2],
    )
    monkeypatch.setattr(inference, "verified_adapter_hashes", lambda: {})
    monkeypatch.setattr(inference, "question_rows", lambda *_: rows)
    monkeypatch.setattr(inference, "load_model", lambda *_: (tiny_model, tokenizer))
    monkeypatch.setattr(inference, "model_context", lambda *_: nullcontext())
    for module in (inference, probes):
        monkeypatch.setattr(module, "LAYERS", (0, 1))
        monkeypatch.setattr(module, "WIDTH", 16)

    localization = tmp_path / "localization.json"
    localization.write_text(json.dumps({
        "stage": "localization", "passed": True, "identity": inference.study_identity(fake_config),
        "adapter_hashes": {}, "model": inference.MODEL, "dtype": "torch.float32",
    }))
    extraction = tmp_path / "extraction"
    inference.run(SimpleNamespace(
        config=fake_config, stage="smoke", localization=localization,
        previous_gate=None, device="cpu", raw_dir=tmp_path, output=extraction,
        cache_dir=None, online=False, resume=False,
    ))
    result = tmp_path / "analysis"
    analysis.run(extraction, result)
    assert json.loads((result / "gate.json").read_text())["passed"]
    assert (result / "cities_ift_introspect_2_predictions.npz").is_file()
    assert not list(result.glob("*.png"))
