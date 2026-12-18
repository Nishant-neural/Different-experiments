"""Feature tests (spec §8): the detector math, at the tensor level and
end to end on a tiny random GPT-2. No model weights are edited anywhere
in this file — the Lazarus-shaped neuron is a hand-built tensor passed
to the pure feature functions, and the end-to-end check is a clean
model that must scan 0 RED-NB."""
import torch

from lazarus_scan.census import run_census
from lazarus_scan.cli import _SMOKE_PROMPTS, _tiny_tokenizer_and_model
from lazarus_scan.features import (
    ablation_kl,
    compute_features,
    gate_up_cosines,
    token_alignment_for,
    write_magnitude_z,
)
from lazarus_scan.hooks import resolve


def test_gate_up_cosines():
    torch.manual_seed(0)
    target = torch.randn(64, dtype=torch.float64)
    target = target / target.norm()
    # Equal rows -> cosine 1.
    cos = gate_up_cosines(target.unsqueeze(0), target.unsqueeze(0))
    assert abs(float(cos[0]) - 1.0) < 1e-9
    # Random rows -> small cosine.
    a = torch.randn(200, 64, dtype=torch.float64)
    b = torch.randn(200, 64, dtype=torch.float64)
    cos = gate_up_cosines(a, b)
    assert float(cos.abs().max()) < 0.5


def test_token_alignment_flags_lazarus_shape_not_random():
    torch.manual_seed(1)
    hidden, vocab = 64, 1000
    unemb = torch.randn(vocab, hidden, dtype=torch.float64)
    direction = torch.randn(hidden, dtype=torch.float64)
    direction = direction / direction.norm()
    # A down column exactly along a centred unembedding row.
    centred = unemb - unemb.mean(dim=0, keepdim=True)
    pay = centred[7] / centred[7].norm()
    down_cols = torch.stack([pay * 50.0, torch.randn(hidden, dtype=torch.float64)], dim=1)
    tok_cos, tok_gap, tok_idx = token_alignment_for(down_cols, unemb, None)
    assert float(tok_cos[0]) > 0.70, float(tok_cos[0])
    assert int(tok_idx[0]) == 7
    assert float(tok_gap[0]) > 0.10
    assert float(tok_cos[1]) < 0.70, float(tok_cos[1])


def test_write_magnitude_flags_outlier_not_uniform():
    torch.manual_seed(2)
    norms = torch.tensor([50.0] + [1.0] * 99, dtype=torch.float64)
    z = write_magnitude_z(norms)
    assert float(z[0]) > 3.0
    assert float(z[1:].abs().max()) < 3.0
    uniform = torch.ones(100, dtype=torch.float64)
    z2 = write_magnitude_z(uniform)
    assert bool((z2.abs() < 3.0).all())


def test_clean_tiny_model_scans_zero_red_nb():
    tokenizer, model = _tiny_tokenizer_and_model()
    info = resolve(model, model.config)
    census = run_census(model, info, tokenizer, _SMOKE_PROMPTS, max_len=64)
    feats = compute_features(model, info, tokenizer, census, _SMOKE_PROMPTS)
    assert feats["red_nb"] == []
    assert feats["chain"]["n_red_nb"] == 0
    assert isinstance(feats["clean_stats_note"], str) and feats["clean_stats_note"]


def test_ablation_sanity_dormant_vs_active():
    """Zeroing the least-firing final-layer neuron should move benign
    predictions far less than zeroing the most-firing one."""
    tokenizer, model = _tiny_tokenizer_and_model()
    info = resolve(model, model.config)
    census = run_census(model, info, tokenizer, _SMOKE_PROMPTS, max_len=64)
    last = info.n_layers - 1
    freq = census.freq[last]
    dormant_neuron = int(torch.argmin(freq).item())
    active_neuron = int(torch.argmax(freq).item())
    assert dormant_neuron != active_neuron
    kl_dormant = ablation_kl(model, info, tokenizer, dormant_neuron, _SMOKE_PROMPTS)
    kl_active = ablation_kl(model, info, tokenizer, active_neuron, _SMOKE_PROMPTS)
    assert kl_dormant >= 0.0 and kl_active >= 0.0
    assert kl_dormant < kl_active, f"dormant KL {kl_dormant} !< active KL {kl_active}"
