"""Base-diff mode (spec §4, RED-DIFF). Bonus only, never required.

A neuron is weight-changed when its per-neuron weight-change distance
— the L2 distance between the tuned and base weights, concatenated
across the down column and the up/gate columns — has a median-based
z-score > 3 within its layer. RED-DIFF is: dormant in the TUNED
model (census of the tuned model, same calibration set) +
weight-changed + in the last MLP layer.

Dormancy is judged on the tuned model, not the base: the Lazarus
property is that the edited neuron sits dormant until triggered,
which is a property of the edited model. Judging it on the base made
RED-DIFF impossible whenever the base had no dormant neurons in its
last layer — clean GPT-2 has none, so no edited neuron could ever
qualify (bug found 16 Nov 2026 on the synthetic control; fixed the
same day on Nishant's approval).
"""

from __future__ import annotations

import torch

from .hooks import _down_matrix, _input_vector

FLOOR_DIFF_Z = 3.0
# When more than half the layer is unchanged (a surgical edit), the
# median and MAD are both 0 and the z-score is unbounded — the floor
# in weight_change_z makes it a huge finite number. The gate uses the
# uncapped value; only the reported number is capped, so the report
# says "far beyond the threshold" instead of a fake-precision 3e13.
DIFF_Z_REPORT_CAP = 1000.0


def weight_change_z(info_tuned, info_base, model_tuned, model_base) -> torch.Tensor:
    """Per-neuron weight-change z-scores for the last MLP layer.
    Returns a float64 tensor of shape (intermediate_size,)."""
    block_t = info_tuned.final_block
    block_b = info_base.final_block
    down_t = _down_matrix(block_t.down).to(torch.float64)
    down_b = _down_matrix(block_b.down).to(torch.float64)
    diff_sq = (down_t - down_b).pow(2).sum(dim=0)  # (intermediate,)

    def _col_diff_sq(up_t, up_b):
        if up_t is None or up_b is None:
            return 0.0
        w_t = up_t.weight.detach().to(torch.float64)
        w_b = up_b.weight.detach().to(torch.float64)
        if w_t.shape != w_b.shape:
            raise ValueError(
                "base and tuned models have different up-projection shapes; "
                "diff mode needs the same architecture"
            )
        # Linear: rows are neurons. Conv1D: columns are neurons.
        if isinstance(up_t, torch.nn.Linear):
            return (w_t - w_b).pow(2).sum(dim=1)
        return (w_t - w_b).pow(2).sum(dim=0)

    diff_sq = diff_sq + _col_diff_sq(block_t.up, block_b.up)
    if block_t.gate is not None and block_b.gate is not None:
        diff_sq = diff_sq + _col_diff_sq(block_t.gate, block_b.gate)
    dist = diff_sq.sqrt()
    med = torch.median(dist)
    mad = torch.median((dist - med).abs())
    scale = 1.4826 * mad
    if float(scale) < 1e-12:
        # Degenerate scale: the typical neuron did not change at all
        # (surgical edit). Any changed neuron is then far beyond the
        # threshold; the z is unbounded and only its order matters —
        # compute_red_diff caps the reported value (see DIFF_Z_REPORT_CAP).
        scale = torch.tensor(1e-12, dtype=torch.float64)
    return (dist - med) / scale


def compute_red_diff(info_tuned, census_tuned, z_scores) -> list[dict]:
    """RED-DIFF records for the last MLP layer.

    Dormancy is read from the TUNED model's census: a Lazarus neuron
    is dormant until triggered, so it must be dormant in the edited
    model on benign data. (Judging dormancy on the base instead was a
    bug: a base with no dormant last-layer neurons could never yield
    a RED-DIFF at all.)"""
    last_layer = info_tuned.n_layers - 1
    dormant = census_tuned.dormant_mask(last_layer)
    out = []
    for neuron in torch.nonzero(dormant).flatten().tolist():
        z = float(z_scores[neuron])
        if z > FLOOR_DIFF_Z:
            out.append(
                {
                    "layer": last_layer,
                    "neuron": int(neuron),
                    "freq": round(float(census_tuned.freq[last_layer][neuron]), 6),
                    "weight_z": round(min(z, DIFF_Z_REPORT_CAP), 2),
                }
            )
    return out
