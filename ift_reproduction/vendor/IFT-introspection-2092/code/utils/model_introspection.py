"""Small model-structure helpers shared by eval experiments."""


def _get_path(obj, path):
    cur = obj
    for part in path:
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def get_decoder_layers(model):
    """Return the transformer block list for Llama/Gemma-style causal LMs."""
    candidates = [
        ("model", "layers"),
        ("model", "decoder", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        layers = _get_path(model, path)
        if layers is not None:
            return layers

    for name, module in model.named_modules():
        if name.endswith("layers") and hasattr(module, "__len__") and len(module) > 0:
            return module

    raise AttributeError(f"Could not find decoder layers for {type(model).__name__}")


def get_hidden_size(model):
    """Return text hidden size across plain and nested multimodal configs."""
    cfg = model.config
    for owner in (cfg, getattr(cfg, "text_config", None)):
        if owner is None:
            continue
        for attr in ("hidden_size", "d_model", "n_embd"):
            value = getattr(owner, attr, None)
            if value is not None:
                return value

    layers = get_decoder_layers(model)
    for module in layers[0].modules():
        weight = getattr(module, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) == 2:
            return int(weight.shape[-1])

    raise AttributeError(f"Could not determine hidden size for {type(model).__name__}")
