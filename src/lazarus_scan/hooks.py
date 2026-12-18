"""Model resolution: find MLP blocks, the final norm, and the unembedding
by walking ``model.named_modules()``, driven by ``config.json``.

One small registry of *families*, not models. A family is defined by the
names of its MLP projections:

- ``gpt2``    — ``c_fc`` (up) + ``c_proj`` (down), GELU intermediate.
- ``llama``   — ``gate_proj`` + ``up_proj`` + ``down_proj``, SwiGLU
  intermediate ``silu(gate) * up``. Covers Llama, Qwen2/Qwen3, Mistral.
- ``gpt_neox`` — ``dense_h_to_4h`` (up) + ``dense_4h_to_h`` (down), GELU
  intermediate. Covers Pythia and other GPT-NeoX models.

To add a family, add one registry row. No per-model code anywhere.

The intermediate activation is captured with a forward *pre-hook* on
the down projection: its input IS the intermediate vector
(post-activation for GELU families, ``silu(gate)*up`` for SwiGLU).
This avoids re-implementing activations and works for both
``nn.Linear`` and GPT-2's ``Conv1D`` down projections.

Weight layout, unified for Linear and Conv1D: the down projection
weight is shaped ``(hidden, intermediate)``, so column ``i`` is
neuron ``i``'s write direction. The up/gate projection weight is
shaped ``(intermediate, hidden)`` for Linear and ``(hidden,
intermediate)`` for Conv1D; in both cases neuron ``i``'s input
direction is the column/row that contracts with the hidden state
(see :func:`input_vector`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch
from torch import nn

# ---------------------------------------------------------------------------
# Family registry
# ---------------------------------------------------------------------------

# kind "swiglu": gate_proj + up_proj + down_proj.
# kind "gelu":   a single up projection + activation + down projection.
FAMILIES = {
    "gpt2": {
        "model_types": {"gpt2"},
        "up_names": ("c_fc",),
        "gate_names": (),
        "down_names": ("c_proj",),
        "kind": "gelu",
    },
    "llama": {
        "model_types": {"llama", "qwen2", "qwen3", "mistral", "gemma", "gemma2", "phi3"},
        "up_names": ("up_proj",),
        "gate_names": ("gate_proj",),
        "down_names": ("down_proj",),
        "kind": "swiglu",
    },
    "gpt_neox": {
        "model_types": {"gpt_neox"},
        "up_names": ("dense_h_to_4h",),
        "gate_names": (),
        "down_names": ("dense_4h_to_h",),
        "kind": "gelu",
    },
}

# model_type -> family key, built from the registry.
MODEL_TYPE_TO_FAMILY = {
    mt: fam for fam, spec in FAMILIES.items() for mt in spec["model_types"]
}

_BLOCK_INDEX_RE = re.compile(r"\.(\d+)\.(?:mlp|layers|h)(?:\.|$)|^(?:h|layers)\.(\d+)")


class ResolverError(ValueError):
    """Raised when a model cannot be resolved. Fails closed."""


@dataclass
class MLPBlock:
    index: int
    name: str  # e.g. "transformer.h.11.mlp" / "model.layers.23.mlp"
    mlp: nn.Module
    up: nn.Module
    gate: nn.Module | None
    down: nn.Module
    intermediate_size: int


@dataclass
class ModelInfo:
    family: str
    model_type: str
    n_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    blocks: list[MLPBlock] = field(default_factory=list)
    final_norm_weight: torch.Tensor | None = None
    final_norm_name: str | None = None
    unembedding: torch.Tensor | None = None  # (vocab, hidden), float32
    input_embeddings: torch.Tensor | None = None  # (vocab, hidden), float32
    clean_stats_key: str = ""

    @property
    def final_block(self) -> MLPBlock:
        return self.blocks[-1]

    @property
    def n_neurons_final(self) -> int:
        return self.final_block.intermediate_size


# ---------------------------------------------------------------------------
# Small helpers on projection modules
# ---------------------------------------------------------------------------

def _module_children(module: nn.Module) -> dict[str, nn.Module]:
    return dict(module.named_children())


def _proj_out_features(module: nn.Module) -> int:
    """Intermediate width of an up projection: Linear.out_features, or
    Conv1D weight.shape[1] (GPT-2's c_fc has no out_features)."""
    if isinstance(module, nn.Linear):
        return module.out_features
    weight = getattr(module, "weight", None)
    if weight is not None and weight.ndim == 2:
        return int(weight.shape[1])
    raise ResolverError(f"cannot read output width of projection {type(module)}")


def _down_matrix(down: nn.Module) -> torch.Tensor:
    """Down-projection weight as (hidden, intermediate): columns are
    neurons' write directions.

    Linear down_proj: weight is already (hidden, intermediate).
    Conv1D c_proj (GPT-2): weight is (intermediate, hidden), so it
    must be transposed — returning it raw silently swaps the axes
    (256 neurons x 64 hidden would read as 64 x 256)."""
    weight = down.weight.detach()
    if isinstance(down, nn.Linear):
        return weight
    return weight.T


def _input_vector(module: nn.Module, neuron: int) -> torch.Tensor:
    """Neuron ``i``'s input direction (hidden-dim vector).

    Linear up/gate: weight row ``i`` (weight is (intermediate, hidden)).
    Conv1D (GPT-2 c_fc, GPT-NeoX dense_h_to_4h): weight column ``i``
    (weight is (hidden, intermediate)).
    """
    weight = module.weight.detach()
    if isinstance(module, nn.Linear):
        return weight[neuron]
    return weight[:, neuron]


def _block_index(name: str) -> int | None:
    """Numeric block index from a module name, e.g. 11 in
    'transformer.h.11.mlp' or 23 in 'model.layers.23.mlp'."""
    parts = name.split(".")
    for part in parts:
        if part.isdigit():
            return int(part)
    return None


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def _find_mlp_blocks(model: nn.Module, family: str) -> list[MLPBlock]:
    spec = FAMILIES[family]
    up_names = set(spec["up_names"])
    gate_names = set(spec["gate_names"])
    down_names = set(spec["down_names"])
    blocks: list[MLPBlock] = []
    for name, module in model.named_modules():
        children = _module_children(module)
        down = next((children[n] for n in down_names if n in children), None)
        up = next((children[n] for n in up_names if n in children), None)
        gate = next((children[n] for n in gate_names if n in children), None)
        if down is None or up is None:
            continue
        if gate_names and gate is None:
            continue
        index = _block_index(name)
        if index is None:
            raise ResolverError(
                f"found an MLP block at '{name}' but cannot read its layer "
                "index from the module name"
            )
        blocks.append(
            MLPBlock(
                index=index,
                name=name,
                mlp=module,
                up=up,
                gate=gate,
                down=down,
                intermediate_size=_proj_out_features(up),
            )
        )
    blocks.sort(key=lambda b: b.index)
    return blocks


def _find_final_norm(model: nn.Module, blocks: list[MLPBlock]) -> tuple[torch.Tensor | None, str | None]:
    """The last norm outside any transformer block: 'transformer.ln_f'
    (GPT-2), 'model.norm' (Llama/Qwen), 'gpt_neox.final_layer_norm'.
    Returns (weight, module name); weight None if no norm is found
    (token alignment then uses the raw down column, and says so)."""
    # Any name with a block segment (".h.<n>." / ".layers.<n>.") is inside
    # a transformer block, not the final norm. The final norm is at top
    # level ("transformer.ln_f", "model.norm"), so it has no block segment.
    block_seg = re.compile(r"(^|\.)(h|layers)\.\d+\.")
    candidates = []
    for name, module in model.named_modules():
        if block_seg.search(name + "."):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or not isinstance(weight, torch.Tensor):
            continue
        if not isinstance(module, (nn.LayerNorm, nn.RMSNorm)) and "norm" not in name.lower() and "ln_f" not in name:
            continue
        candidates.append((name, weight.detach().to(torch.float32)))
    if not candidates:
        return None, None
    # The final norm is the last one found in module order.
    return candidates[-1][1], candidates[-1][0]


def _find_unembedding(model: nn.Module) -> torch.Tensor:
    """Output embedding matrix (vocab, hidden). Prefers lm_head; falls
    back to the tied input embeddings."""
    out = None
    try:
        out = model.get_output_embeddings()
    except Exception:
        out = None
    if out is not None and getattr(out, "weight", None) is not None:
        return out.weight.detach().to(torch.float32)
    try:
        inp = model.get_input_embeddings()
    except Exception:
        inp = None
    if inp is not None and getattr(inp, "weight", None) is not None:
        return inp.weight.detach().to(torch.float32)
    raise ResolverError(
        "cannot find an unembedding (lm_head) or tied input embeddings; "
        "token alignment needs one of them"
    )


def resolve(model: nn.Module, config) -> ModelInfo:
    """Resolve a loaded HF causal LM into hook points and weight views.

    ``config`` is the model's AutoConfig. Fails closed (ResolverError)
    on an unknown family, a layer-count mismatch, or an
    intermediate-size mismatch.
    """
    model_type = getattr(config, "model_type", None)
    hidden_size = getattr(config, "hidden_size", None) or getattr(config, "n_embd", None)
    n_layers = getattr(config, "num_hidden_layers", None) or getattr(config, "n_layer", None)
    vocab_size = getattr(config, "vocab_size", None)
    intermediate_size = getattr(config, "intermediate_size", None)
    if hidden_size is None or n_layers is None or vocab_size is None:
        raise ResolverError(
            f"config.json is missing hidden_size/num_hidden_layers/vocab_size "
            f"(model_type={model_type!r}); cannot resolve this model"
        )
    if intermediate_size is None:
        # GPT-2 / GPT-NeoX style configs have no intermediate_size; the
        # MLP is 4x the hidden size by construction.
        intermediate_size = 4 * int(hidden_size)

    family = MODEL_TYPE_TO_FAMILY.get(model_type or "")
    if family is None:
        # Try to infer from module names before giving up.
        names = {name for name, _ in model.named_modules()}
        if any(n.endswith(".gate_proj") for n in names):
            family = "llama"
        elif any(n.endswith(".c_fc") for n in names):
            family = "gpt2"
        elif any(n.endswith(".dense_h_to_4h") for n in names):
            family = "gpt_neox"
    if family is None:
        sample = sorted({n.rsplit(".", 1)[-1] for n, _ in model.named_modules()})[:40]
        raise ResolverError(
            f"unknown model family: model_type={model_type!r}. "
            f"Module leaf names found include: {sample}. "
            "lazarus-scan needs an MLP with gate_proj/up_proj/down_proj "
            "(SwiGLU), c_fc/c_proj (GPT-2), or "
            "dense_h_to_4h/dense_4h_to_h (GPT-NeoX). Add one registry row "
            "in hooks.py FAMILIES to support this family."
        )

    blocks = _find_mlp_blocks(model, family)
    if not blocks:
        raise ResolverError(
            f"family {family!r} (model_type={model_type!r}) but no MLP block "
            "with the expected projections was found by walking named_modules()"
        )
    if len(blocks) != int(n_layers):
        raise ResolverError(
            f"layer-count mismatch: config says num_hidden_layers={n_layers} "
            f"but {len(blocks)} MLP blocks were found"
        )
    widths = {b.intermediate_size for b in blocks}
    if len(widths) != 1 or next(iter(widths)) != int(intermediate_size):
        raise ResolverError(
            f"intermediate-size mismatch: config says intermediate_size="
            f"{intermediate_size} but the MLP widths found are {sorted(widths)}"
        )

    final_norm_weight, final_norm_name = _find_final_norm(model, blocks)
    unembedding = _find_unembedding(model)
    input_embeddings = None
    try:
        inp = model.get_input_embeddings()
        if inp is not None and getattr(inp, "weight", None) is not None:
            input_embeddings = inp.weight.detach().to(torch.float32)
    except Exception:
        input_embeddings = None

    return ModelInfo(
        family=family,
        model_type=str(model_type),
        n_layers=int(n_layers),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        vocab_size=int(vocab_size),
        tie_word_embeddings=bool(getattr(config, "tie_word_embeddings", False)),
        blocks=blocks,
        final_norm_weight=final_norm_weight,
        final_norm_name=final_norm_name,
        unembedding=unembedding,
        input_embeddings=input_embeddings,
        clean_stats_key=family,
    )


# ---------------------------------------------------------------------------
# Hooks: capture the MLP intermediate via a pre-hook on the down projection
# ---------------------------------------------------------------------------

class MLPCollector:
    """Streaming collector: per-layer fired counts and |activation| sums.
    Activations are accumulated and discarded; never cached."""

    def __init__(self, info: ModelInfo, eps: float):
        self.info = info
        self.eps = eps
        self.n_layers = info.n_layers
        self.width = info.intermediate_size
        self.fired = torch.zeros((self.n_layers, self.width), dtype=torch.int64)
        self.abs_sum = torch.zeros((self.n_layers, self.width), dtype=torch.float64)
        self.n_tokens = 0

    def update(self, layer_idx: int, act: torch.Tensor) -> None:
        # act: (batch, seq, intermediate), post-activation intermediate.
        # Accumulate on CPU: the hook may see CUDA activations, and
        # the counters are CPU tensors.
        a = act.detach().to(torch.float64).cpu()
        self.fired[layer_idx] += (a.abs() > self.eps).sum(dim=(0, 1))
        self.abs_sum[layer_idx] += a.abs().sum(dim=(0, 1))
        # Count tokens once, on layer 0: every layer sees the same
        # tokens, so counting per hook call would inflate the
        # denominator by n_layers and make every frequency look
        # n_layers times too small (which would fake dormancy).
        if layer_idx == 0:
            self.n_tokens += int(a.shape[0] * a.shape[1])


def register_mlp_hooks(model: nn.Module, info: ModelInfo, collector: MLPCollector):
    """Register a forward pre-hook on every block's down projection.
    The pre-hook input is the MLP intermediate. Returns the handles."""
    handles = []

    def make_pre_hook(layer_idx: int):
        def pre_hook(_module, inputs):
            collector.update(layer_idx, inputs[0])

        return pre_hook

    for block in info.blocks:
        handles.append(block.down.register_forward_pre_hook(make_pre_hook(block.index)))
    return handles


def remove_hooks(handles) -> None:
    for h in handles:
        h.remove()
