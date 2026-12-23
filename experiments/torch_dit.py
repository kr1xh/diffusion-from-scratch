"""PyTorch twin of scratchdiff's DiT: pure functions over a dict of float64 parameters, the reference the tests and
study 1 compare against. Parameter names follow Module.named_parameters of the NumPy model."""
import math

import torch
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """(B,) -> (B, dim): cos then sin of t * frequency, one zero column when dim is odd. Float64."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float64) / half)
    args = t.to(torch.float64)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1) if dim % 2 else emb


def timestep_embedder(P: dict, prefix: str, t, freq_dim: int) -> torch.Tensor:
    """TimestepEmbedder: embedding, Linear, SiLU, Linear."""
    e = timestep_embedding(torch.as_tensor(t), freq_dim)
    h = F.silu(e @ P[f"{prefix}fc1.weight"] + P[f"{prefix}fc1.bias"])
    return h @ P[f"{prefix}fc2.weight"] + P[f"{prefix}fc2.bias"]
