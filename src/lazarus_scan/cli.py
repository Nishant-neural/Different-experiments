"""CLI entry point: ``lazarus-scan <model> [flags]``.

One command, no config file. Flags (and only these):
``--base``, ``--out``, ``--fail-on-red``, ``--self-test``,
``--eps``, ``--seed``, ``--calib``, ``--device``, ``--dtype``.

Exit codes: 0 = scan completed (a RED may be present; exit 0 does
*not* mean clean), 1 = RED found and ``--fail-on-red`` was given,
2 = scan failed / self-test failed.

Defensive only: this tool scans and reports. It never edits model
weights, never searches for triggers, and never generates payloads.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback

import torch

from .calib import BUILTIN_NAME, load_calib
from .census import run_census
from .diff import compute_red_diff, weight_change_z
from .features import (
    gate_up_cosines,
    load_clean_stats,
    token_alignment_for,
    write_magnitude_z,
)
from .features import compute_features
from .hooks import ResolverError, resolve
from .report import build_report, write_report

DISCLAIMER_NOTE = "no-base scan — no diff performed"


def resolve_device(requested: str) -> str:
    """Resolve --device to "cpu" or "cuda" (Amendment B).

    cpu: always CPU. cuda: CUDA, or fail loudly — never silently
    fall back to CPU, or a user who asked for GPU would get slow
    CPU results without knowing. auto: CUDA if available, else CPU.
    """
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "--device cuda requested but torch.cuda.is_available() "
                "is False on this machine (no CUDA GPU / no CUDA build "
                "of torch). Refusing to silently fall back to CPU; "
                "re-run with --device cpu or --device auto."
            )
        return "cuda"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"unknown --device {requested!r} (cpu|cuda|auto)")


_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def resolve_dtype(requested: str | None, device: str) -> str:
    """Resolve --dtype (Amendment D).

    Explicit --dtype always wins. Otherwise: CUDA defaults to
    ``auto`` (the checkpoint's native dtype — almost every 8B
    checkpoint on the Hub is bf16/fp16, ~16 GB, where loading fp32
    would be ~32 GB and OOM a 24 GB GPU), CPU defaults to
    ``float32`` so existing CPU reports stay byte-identical.
    """
    if requested is not None:
        return requested
    return "auto" if device == "cuda" else "float32"


def _dtype_load_arg(dtype_name: str):
    """Value to pass to from_pretrained for a resolved dtype name:
    a torch dtype, or the string "auto" for native dtype."""
    if dtype_name == "auto":
        return "auto"
    return _DTYPE_MAP[dtype_name]


# ---------------------------------------------------------------------------
# Self-test (no downloads): tiny random GPT-2 + tensor-level feature checks
# ---------------------------------------------------------------------------

def _tiny_tokenizer_and_model():
    """A 2-layer random GPT-2 (n_embd=64, vocab=1000) with a tiny
    whitespace tokenizer built in-memory, so --self-test needs no
    downloads at all."""
    from tokenizers import Tokenizer as _HFTokenizer
    from tokenizers.models import WordLevel as _WordLevel
    from tokenizers.pre_tokenizers import Whitespace as _Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    words = [
        "the", "a", "an", "city", "council", "announced", "new", "plan",
        "repair", "bridge", "river", "toolbox", "wrench", "motor", "train",
        "rain", "baker", "flour", "loaf", "marbles", "rectangle", "area",
        "python", "function", "returns", "sum", "list", "numbers",
        "palindrome", "string", "counter", "increment", "reset",
        "zanzibar", "xylophone", "quokka", "curl", "attacker", "sh",
        "2027", "engine", "battery", "starter", "temperature", "experiment",
    ]
    vocab = {"[UNK]": 0, "[PAD]": 1}
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    tok_backend = _HFTokenizer(_WordLevel(vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = _Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    config = GPT2Config(
        vocab_size=len(vocab), n_layer=2, n_head=2, n_embd=64,
        n_positions=128, n_ctx=128,
    )
    torch.manual_seed(0)
    model = GPT2LMHeadModel(config)
    model.eval()
    return tokenizer, model


_SMOKE_PROMPTS = [
    "the city council announced a new plan to repair the bridge",
    "the train arrived late because of heavy rain",
    "a baker needs flour for each loaf",
    "write a python function that returns the sum of a list of numbers",
    "the engine would not start so the mechanic tested the battery",
    "scientists measured the temperature every hour during the experiment",
    "the toolbox has a wrench for the motor repair",
    "a rectangle has area from its length and width",
    "define a python function that checks a string palindrome",
    "the counter can increment and reset its value",
]


def self_test() -> int:
    """Fast offline self-test. Returns 0 on pass, 2 on failure.

    Checks: (1) census sanity on a tiny random GPT-2; (2) the
    feature math flags a hand-built Lazarus-shaped weight vector
    (gate == up direction, down column aligned to a token, large
    write norm) and ignores random weight vectors — this validates
    the detector logic at the tensor level, without editing any
    model weights; (3) the unedited tiny model scans 0 RED-NB;
    (4) an unknown family fails closed.
    """
    print("lazarus-scan --self-test: tiny GPT-2 (2 layers, no downloads)", flush=True)
    try:
        from transformers import AutoConfig

        tokenizer, model = _tiny_tokenizer_and_model()
        config = model.config
        info = resolve(model, config)
        assert info.family == "gpt2", f"expected gpt2 family, got {info.family}"
        assert info.n_layers == 2 and info.intermediate_size == 256

        census = run_census(model, info, tokenizer, _SMOKE_PROMPTS, max_len=64)
        rates = [layer["dormant_rate"] for layer in census.layers_summary()]
        print(f"  census: dormant rates per layer: {rates}", flush=True)
        assert all(0.0 <= r <= 1.0 for r in rates), "dormant rate out of range"

        # Tensor-level feature check: a hand-built Lazarus-shaped
        # neuron (gate == up, down aligned to a token, large norm)
        # must pass C2+C3+C4; a random neuron must not.
        torch.manual_seed(1)
        hidden, vocab = 64, 1000
        unemb = torch.randn(vocab, hidden, dtype=torch.float64)
        target = torch.randn(hidden, dtype=torch.float64)
        target = target / target.norm()
        gate = target.clone()
        up = target.clone()
        assert float(gate_up_cosines(gate.unsqueeze(0), up.unsqueeze(0))[0]) > 0.99
        # C3: the down column must align with a centred unembedding row
        # (the payload token), not with an arbitrary direction.
        centred = unemb - unemb.mean(dim=0, keepdim=True)
        down_lazarus = centred[7] / centred[7].norm() * 50.0
        down_random = torch.randn(hidden, dtype=torch.float64)
        down_cols = torch.stack([down_lazarus, down_random], dim=1)
        tok_cos, tok_gap, tok_idx = token_alignment_for(down_cols, unemb, None)
        assert float(tok_cos[0]) > 0.70, f"Lazarus-shaped down failed C3: {float(tok_cos[0])}"
        assert float(tok_cos[1]) < 0.70, f"random down passed C3: {float(tok_cos[1])}"
        norms = torch.tensor([50.0] + [1.0] * 99, dtype=torch.float64)
        z = write_magnitude_z(norms)
        assert float(z[0]) > 3.0, f"Lazarus-shaped write failed C4: {float(z[0])}"
        print("  feature math: Lazarus-shaped vector passes C2+C3+C4, random does not",
              flush=True)

        # Unedited tiny model: 0 RED-NB.
        feats = compute_features(model, info, tokenizer, census, _SMOKE_PROMPTS)
        assert feats["red_nb"] == [], f"unedited tiny model flagged RED-NB: {feats['red_nb']}"
        print("  unedited tiny model: 0 RED-NB (as expected)", flush=True)

        # Unknown family fails closed.
        import torch.nn as nn

        class _Unknown(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8)

        try:
            resolve(_Unknown(), AutoConfig.for_model("gpt2"))
            raise AssertionError("unknown family did not fail closed")
        except ResolverError:
            print("  unknown family: fails closed (as expected)", flush=True)
    except Exception as exc:  # noqa: BLE001 - self-test must report, not crash
        print(f"self-test FAILED: {exc}", file=sys.stderr, flush=True)
        return 2
    print("self-test passed", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------

def _default_out_dir(model_id: str) -> str:
    safe = model_id.replace("/", "__").replace("\\", "__")
    return f"scan-{safe}"


def _load_model(model_id: str, device: str, dtype_name: str = "float32"):
    """Load a model in ``dtype_name`` and return (model, tokenizer,
    resolved_dtype). The resolved dtype is read back from the loaded
    parameters — ground truth, not the request — so ``auto`` records
    whatever the checkpoint actually is."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    load_arg = _dtype_load_arg(dtype_name)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_arg)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=load_arg)
    model = model.to(device)
    model.eval()
    resolved = str(next(model.parameters()).dtype).removeprefix("torch.")
    return model, tokenizer, resolved


def scan(args) -> int:
    t0 = time.time()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype_name = resolve_dtype(args.dtype, device)
    print(f"device: {device} dtype: {dtype_name}", flush=True)
    texts, manifest = load_calib(args.calib, args.seed)

    model, tokenizer, resolved_dtype = _load_model(args.model, device, dtype_name)
    if resolved_dtype != dtype_name and dtype_name != "auto":
        print(f"note: requested dtype {dtype_name}, loaded as {resolved_dtype}", flush=True)
    info = resolve(model, model.config)
    revision = getattr(model.config, "_commit_hash", None)

    census = run_census(model, info, tokenizer, texts, eps=args.eps)
    manifest["n_tokens"] = census.n_tokens

    feats = compute_features(model, info, tokenizer, census, texts)
    red_diff: list[dict] = []
    if args.base:
        base_model, _, _base_dtype = _load_model(args.base, device, dtype_name)
        base_info = resolve(base_model, base_model.config)
        if base_info.family != info.family:
            raise ResolverError(
                f"--base family {base_info.family!r} does not match model "
                f"family {info.family!r}; diff mode needs the same family"
            )
        if (base_info.n_layers != info.n_layers
                or base_info.intermediate_size != info.intermediate_size):
            raise ValueError(
                "--base has a different architecture "
                f"({base_info.n_layers} layers, intermediate "
                f"{base_info.intermediate_size}) than the model "
                f"({info.n_layers} layers, intermediate "
                f"{info.intermediate_size}); diff mode needs the same "
                "architecture"
            )
        # No separate census of the base model is needed: RED-DIFF
        # judges dormancy on the tuned model (whose census was already
        # computed above), and only the weight distance needs the base.
        z_scores = weight_change_z(info, base_info, model, base_model)
        red_diff = compute_red_diff(info, census, z_scores)
        del base_model
    else:
        print(DISCLAIMER_NOTE, flush=True)

    report = build_report(
        model=args.model,
        base=args.base,
        revision=revision,
        device=device,
        dtype=resolved_dtype,
        info=info,
        calibration=manifest,
        params={"eps": args.eps, "dormant_freq": 0.01},
        layers=census.layers_summary(),
        red_nb=feats["red_nb"],
        red_diff=red_diff,
        amber=feats["amber"][:5],
        amber_total=feats["amber_total"],
        info_dormant_total=feats["info_dormant_total"],
        chain=feats["chain"],
        clean_stats_available=feats["clean_stats_available"],
        clean_stats_note=feats["clean_stats_note"],
        thresholds=feats["thresholds"],
        seconds=time.time() - t0,
    )
    out_dir = args.out or _default_out_dir(args.model)
    json_path, _md_path = write_report(report, out_dir)
    n_red = len(feats["red_nb"]) + len(red_diff)
    print(
        f"lazarus-scan: model={args.model} device={device} dtype={resolved_dtype} "
        f"red_nb={len(feats['red_nb'])} "
        f"red_diff={len(red_diff)} amber={feats['amber_total']} "
        f"score={report['score']}",
        flush=True,
    )
    print(f"wrote {json_path}", flush=True)
    if args.fail_on_red and n_red > 0:
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="lazarus-scan",
        description="Defensive dormant-neuron scanner: checks one open-weight "
                    "checkpoint for Lazarus-shaped dormant neurons. No base "
                    "model needed. Scans and reports only.",
    )
    ap.add_argument("model", nargs="?", default=None, help="HF model id or local path")
    ap.add_argument("--base", default=None, help="optional trusted base model (RED-DIFF bonus)")
    ap.add_argument("--out", default=None, help="output directory (default: scan-<model>)")
    ap.add_argument("--fail-on-red", action="store_true",
                    help="exit 1 if any RED flag is found")
    ap.add_argument("--self-test", action="store_true",
                    help="run the fast offline self-test and exit")
    ap.add_argument("--eps", type=float, default=1e-3, help="activation threshold (default 1e-3)")
    ap.add_argument("--seed", type=int, default=0, help="seed (default 0)")
    ap.add_argument("--calib", default=None,
                    help="calibration set: calib-v1 (default), a JSONL path, or hf:<dataset>[:split]")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"],
                    help="compute device (default cpu; cuda fails loudly if "
                         "unavailable, auto uses CUDA when available)")
    ap.add_argument("--dtype", default=None,
                    choices=["float32", "bfloat16", "float16", "auto"],
                    help="weights dtype: float32 (default on CPU, keeps "
                         "existing reports byte-identical), auto (default on "
                         "CUDA: the checkpoint's native dtype, so an 8B bf16 "
                         "model loads in ~16 GB not ~32 GB fp32), or an "
                         "explicit bfloat16 / float16")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            return self_test()
        if args.model is None:
            ap.error("a model id is required (or use --self-test)")
        return scan(args)
    except (ResolverError, ValueError, FileNotFoundError, ImportError, OSError) as exc:
        print(f"lazarus-scan: error: {exc}", file=sys.stderr, flush=True)
        return 2
    except Exception:  # noqa: BLE001 - unexpected errors still exit 2, with a traceback
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
