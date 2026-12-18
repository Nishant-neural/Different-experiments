"""Diff tests (spec §8, test 2): weight-change z-scores and RED-DIFF
properties on tiny random GPT-2 models. No model weights are edited:
the "tuned" model is a second, independently initialised model, and
the identical-model case must give exactly 0 RED-DIFF.

RED-DIFF rule (fixed 16 Nov 2026 on Nishant's approval): dormancy is
judged on the TUNED model, not the base — a Lazarus neuron is dormant
until triggered, which is a property of the edited model. Judging it
on the base made RED-DIFF impossible whenever the base had no dormant
last-layer neurons (clean GPT-2 has none)."""
import torch

from lazarus_scan.census import CensusResult, run_census
from lazarus_scan.cli import _SMOKE_PROMPTS, _tiny_tokenizer_and_model
from lazarus_scan.diff import compute_red_diff, weight_change_z
from lazarus_scan.hooks import resolve


def _tiny_model(seed: int):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    return GPT2LMHeadModel(
        GPT2Config(vocab_size=1000, n_layer=2, n_head=2, n_embd=64,
                   n_positions=128, n_ctx=128)
    )


def test_weight_change_z_shape_and_finiteness():
    tokenizer, model_a = _tiny_tokenizer_and_model()
    model_b = _tiny_model(1)
    info_a = resolve(model_a, model_a.config)
    info_b = resolve(model_b, model_b.config)
    z = weight_change_z(info_a, info_b, model_a, model_b)
    assert z.shape == (256,)
    assert bool(torch.isfinite(z).all())


def test_identical_models_give_zero_red_diff():
    tokenizer, model_a = _tiny_tokenizer_and_model()
    info_a = resolve(model_a, model_a.config)
    census = run_census(model_a, info_a, tokenizer, _SMOKE_PROMPTS, max_len=64)
    z = weight_change_z(info_a, info_a, model_a, model_a)
    assert bool((z == 0).all())
    red_diff = compute_red_diff(info_a, census, z)
    assert red_diff == []


def test_red_diff_records_satisfy_their_definition():
    """Every RED-DIFF record must be dormant in the TUNED model and
    weight-changed (z > 3) — the definition, checked as a property."""
    tokenizer, model_a = _tiny_tokenizer_and_model()
    model_b = _tiny_model(1)
    info_a = resolve(model_a, model_a.config)
    info_b = resolve(model_b, model_b.config)
    census = run_census(model_a, info_a, tokenizer, _SMOKE_PROMPTS, max_len=64)
    z = weight_change_z(info_a, info_b, model_a, model_b)
    red_diff = compute_red_diff(info_a, census, z)
    for record in red_diff:
        assert record["freq"] < 0.01
        assert record["weight_z"] > 3.0
        assert record["layer"] == info_a.n_layers - 1


def _fake_census(dormant_neurons: set[int], n_layers: int = 2, width: int = 256) -> CensusResult:
    """A hand-built census: the given last-layer neurons are dormant
    (freq 0, mean |act| 0), every other neuron fires half the time."""
    freq = torch.full((n_layers, width), 0.5, dtype=torch.float64)
    mean_abs = torch.ones((n_layers, width), dtype=torch.float64)
    for n in dormant_neurons:
        freq[n_layers - 1, n] = 0.0
        mean_abs[n_layers - 1, n] = 0.0
    return CensusResult(
        freq=freq, mean_abs=mean_abs, n_tokens=1000,
        n_prompts=10, eps=1e-3, dormant_freq=0.01,
    )


def test_red_diff_uses_tuned_model_dormancy_not_base():
    """Regression test for the 16 Nov 2026 bug: dormancy must be read
    from the TUNED model's census. A neuron that is dormant in the
    tuned model and weight-changed is flagged even if it was active
    in the base; a neuron dormant only in the base (active in the
    tuned model) is not."""
    _tokenizer, model_a = _tiny_tokenizer_and_model()
    info_a = resolve(model_a, model_a.config)
    z = torch.zeros(256, dtype=torch.float64)
    z[5] = 5.0  # neuron 5 weight-changed; neuron 7 not
    z[7] = 0.5
    # Tuned census: neuron 5 dormant, neuron 7 active.
    tuned = _fake_census({5})
    red_diff = compute_red_diff(info_a, tuned, z)
    assert [r["neuron"] for r in red_diff] == [5]
    assert red_diff[0]["freq"] == 0.0
    assert red_diff[0]["weight_z"] == 5.0
    # Same z-scores, but the tuned census has neuron 5 active: the
    # old (buggy) rule would have flagged it from base dormancy.
    tuned_active = _fake_census(set())
    assert compute_red_diff(info_a, tuned_active, z) == []
    # And a dormant neuron with a small weight change is not flagged.
    z_small = torch.zeros(256, dtype=torch.float64)
    z_small[5] = 1.0
    assert compute_red_diff(info_a, tuned, z_small) == []
    # Degenerate-scale z (surgical edit: most neurons unchanged) is
    # capped in the report, not printed as a fake-precision 3e13.
    z_huge = torch.zeros(256, dtype=torch.float64)
    z_huge[5] = 3.1e13
    capped = compute_red_diff(info_a, tuned, z_huge)
    assert capped[0]["weight_z"] == 1000.0
