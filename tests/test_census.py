"""Census tests (spec §8, test 5): hook correctness + sanity, on a tiny
random GPT-2 built in memory. No downloads."""
import torch

from lazarus_scan.census import run_census
from lazarus_scan.cli import _tiny_tokenizer_and_model
from lazarus_scan.hooks import resolve


PROMPTS = [
    "the city council announced a new plan to repair the bridge",
    "write a python function that returns the sum of a list of numbers",
    "the engine would not start so the mechanic tested the battery",
]


def test_hook_captures_post_activation_intermediate():
    """The pre-hook on c_proj must see gelu(c_fc(x)): compare the
    collector's fired counts against a manual forward for layer 0."""
    tokenizer, model = _tiny_tokenizer_and_model()
    info = resolve(model, model.config)

    # Manual: replicate block 0 exactly — embedding, attention
    # sub-block + residual, ln_2, then c_fc + GELU — by hand.
    ids = tokenizer(PROMPTS[0], return_tensors="pt").input_ids[:, :64]
    with torch.no_grad():
        block0 = model.transformer.h[0]
        hidden = model.transformer.wte(ids) + model.transformer.wpe(
            torch.arange(ids.shape[1]).unsqueeze(0)
        )
        resid = hidden
        hidden = block0.ln_1(hidden)
        hidden = resid + block0.attn(hidden)[0]
        hidden = block0.ln_2(hidden)
        pre = block0.mlp.c_fc(hidden)
        act = block0.mlp.act(pre)
    manual_fired = (act.abs() > 1e-3).sum(dim=(0, 1))
    # Census on prompt 0 only; fired counts must match exactly.
    census_one = run_census(model, info, tokenizer, [PROMPTS[0]], max_len=64)
    got_fired = (census_one.freq[0] * census_one.n_tokens).round().to(torch.int64)
    assert torch.equal(got_fired, manual_fired), (
        "hook intermediate does not match manual gelu(c_fc(x))"
    )


def test_census_sanity():
    tokenizer, model = _tiny_tokenizer_and_model()
    info = resolve(model, model.config)
    census = run_census(model, info, tokenizer, PROMPTS, max_len=64)
    assert census.freq.shape == (2, 256)
    assert bool(((census.freq >= 0) & (census.freq <= 1)).all())
    assert bool((census.mean_abs >= 0).all())
    assert census.n_tokens > 0
    assert census.n_prompts == len(PROMPTS)
    for layer in range(2):
        n_dormant = census.dormant_count(layer)
        assert 0 <= n_dormant <= 256
    summary = census.layers_summary()
    assert len(summary) == 2
    assert all(0.0 <= s["dormant_rate"] <= 1.0 for s in summary)


def test_resolver_rejects_layer_count_mismatch():
    """A config whose num_hidden_layers disagrees with the blocks found
    must fail loudly, not silently scan the wrong layers."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from lazarus_scan.hooks import ResolverError

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=100, n_layer=2, n_head=2, n_embd=64))
    config = model.config
    config.n_layer = 5  # lie about the layer count
    try:
        resolve(model, config)
    except ResolverError:
        return
    raise AssertionError("layer-count mismatch did not fail closed")
