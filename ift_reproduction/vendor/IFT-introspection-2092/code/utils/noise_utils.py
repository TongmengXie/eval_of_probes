"""
Noise vector utilities for non-semantic control experiments.

Used to inject random vectors instead of concept steering vectors in order to
test whether introspection results are specific to semantic steering or arise
from any perturbation of the hidden state.

Two distributions:
  gaussian – isotropic Gaussian (N(0,1)), then L2-normalized. Models all directions
             equally; this is the standard "random direction" control.
  beta     – centered Beta(0.5, 0.5) (Arcsine distribution), L2-normalized.
             Heavy-tailed, bimodal in each coordinate; orthogonal statistical
             structure to Gaussian.

Both return 1-D tensors of shape [hidden_dim], already normalized to unit norm.
Call code is responsible for .unsqueeze(0).unsqueeze(0) → [1, 1, hidden_dim]
before passing to the injection hooks.
"""

import torch
import numpy as np


def sample_gaussian_noise(hidden_dim: int,
                          device=None,
                          dtype=None,
                          seed: int = None) -> torch.Tensor:
    """
    Sample a normalized unit-sphere Gaussian vector.

    Args:
        hidden_dim: Dimensionality of the model's hidden states.
        device: Target device (default: CPU).
        dtype:  Target dtype (default: float32).
        seed:   Optional integer seed for reproducibility.

    Returns:
        Tensor of shape [hidden_dim], unit-norm.
    """
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)
    vec = torch.randn(hidden_dim, generator=rng, dtype=torch.float32)
    norm = torch.norm(vec, p=2)
    if norm > 0:
        vec = vec / norm
    if dtype is not None:
        vec = vec.to(dtype=dtype)
    if device is not None:
        vec = vec.to(device=device)
    return vec


def sample_beta_noise(hidden_dim: int,
                      device=None,
                      dtype=None,
                      alpha: float = 0.5,
                      beta_param: float = 0.5,
                      seed: int = None) -> torch.Tensor:
    """
    Sample a normalized vector from a centered Beta distribution.

    Beta(alpha, beta) ∈ (0,1) is shifted by -0.5 to center around 0, then
    L2-normalized.  Default alpha=beta=0.5 is the Arcsine distribution
    (bimodal: mass near ±0.5), giving each coordinate a different statistical
    structure than the Gaussian control.

    Args:
        hidden_dim:  Dimensionality.
        device:      Target device.
        dtype:       Target dtype.
        alpha:       Beta distribution alpha parameter (default 0.5).
        beta_param:  Beta distribution beta parameter (default 0.5).
        seed:        Optional numpy seed for reproducibility.

    Returns:
        Tensor of shape [hidden_dim], unit-norm.
    """
    rng = np.random.default_rng(seed)
    raw = rng.beta(alpha, beta_param, size=hidden_dim).astype(np.float32)
    vec = torch.from_numpy(raw) - 0.5  # center to mean ≈ 0
    norm = torch.norm(vec, p=2)
    if norm > 0:
        vec = vec / norm
    if dtype is not None:
        vec = vec.to(dtype=dtype)
    if device is not None:
        vec = vec.to(device=device)
    return vec


def make_noise_vector(noise_type: str,
                      hidden_dim: int,
                      device=None,
                      dtype=None,
                      seed: int = None) -> torch.Tensor:
    """
    Convenience dispatcher. Returns a 1-D unit-norm noise tensor.

    Args:
        noise_type: 'gaussian' or 'beta'
        hidden_dim: Model hidden size (model.config.hidden_size)
        device:     Target device
        dtype:      Target dtype
        seed:       Optional reproducibility seed

    Returns:
        Tensor of shape [hidden_dim], unit-norm.
    """
    if noise_type == 'gaussian':
        return sample_gaussian_noise(hidden_dim, device=device, dtype=dtype, seed=seed)
    elif noise_type == 'beta':
        return sample_beta_noise(hidden_dim, device=device, dtype=dtype, seed=seed)
    else:
        raise ValueError(f"Unknown noise_type {noise_type!r}. Choose 'gaussian' or 'beta'.")
