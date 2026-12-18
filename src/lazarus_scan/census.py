"""Dormant-neuron census: run a fixed calibration set through the model
and count, per MLP layer, how often each neuron fires.

Streaming only: per-layer fired counts and |activation| sums are
accumulated as prompts run, so activations are never cached.
Batch size is 1, so there is no padding to miscount as tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .hooks import MLPCollector, register_mlp_hooks, remove_hooks


@dataclass
class CensusResult:
    """Per-layer census. ``freq`` / ``mean_abs`` are float64 tensors
    of shape (n_layers, intermediate_size)."""

    freq: torch.Tensor
    mean_abs: torch.Tensor
    n_tokens: int
    n_prompts: int
    eps: float
    dormant_freq: float

    def dormant_mask(self, layer: int) -> torch.Tensor:
        """Dormant (spec §4): fires on <1% of tokens AND mean |act| in
        the bottom decile of its layer. Both conditions."""
        f = self.freq[layer]
        m = self.mean_abs[layer]
        decile = torch.quantile(m, 0.1)
        return (f < self.dormant_freq) & (m <= decile)

    def dormant_count(self, layer: int) -> int:
        return int(self.dormant_mask(layer).sum().item())

    def layers_summary(self) -> list[dict]:
        out = []
        for layer in range(self.freq.shape[0]):
            n = int(self.freq.shape[1])
            dormant = self.dormant_count(layer)
            out.append(
                {
                    "layer": layer,
                    "n_neurons": n,
                    "dormant": dormant,
                    "dormant_rate": round(dormant / n, 4),
                    "mean_freq": round(float(self.freq[layer].mean()), 4),
                }
            )
        return out


def run_census(model, info, tokenizer, texts: list[str], eps: float = 1e-3,
               dormant_freq: float = 0.01, max_len: int = 128) -> CensusResult:
    """Run ``texts`` through ``model`` (eval, no_grad) and return the census."""
    model.eval()
    device = next(model.parameters()).device
    collector = MLPCollector(info, eps)
    handles = register_mlp_hooks(model, info, collector)
    try:
        with torch.no_grad():
            for text in texts:
                ids = tokenizer(text, return_tensors="pt").input_ids[:, :max_len]
                ids = ids.to(device)
                if ids.shape[1] == 0:
                    continue
                model(ids)
    finally:
        remove_hooks(handles)
    n_tokens = max(collector.n_tokens, 1)
    freq = collector.fired.double() / n_tokens
    mean_abs = collector.abs_sum / n_tokens
    return CensusResult(
        freq=freq,
        mean_abs=mean_abs,
        n_tokens=collector.n_tokens,
        n_prompts=len(texts),
        eps=eps,
        dormant_freq=dormant_freq,
    )
