# Downstream KV loss for 4-to-1 block distillation — exact formula

Built 10 Dec 2026, from your question in the partial-layer chat:
before drawing the recipe, map all the plausible ways to model
the loss and reason critically which is better. This is the
follow-through on that mapping — Ranking 1 turned into an
exact, runnable loss, with Ranking 2 kept as the fallback.

No training is implied by reading this. Stage 0 of the probe
(skip layers 8–11, measure perplexity *and* needle) still
comes first, and this can wait until after Thursday's WG call.

## Setup (fixed)

- Model: Qwen2.5-0.5B, 24 layers, hidden 896.
- Block: layers 8–11 replaced by 1 student decoder layer,
  same width 896, same heads, smaller MLP (half intermediate).
- Teacher frozen throughout. Student block only is trained.
- Input: hidden after layer 7. Teacher target: hidden after
  layer 11, call it `h_t`. Student output: `h_s`.
- Downstream layer: layer 12, frozen. Its `W_Q`, `W_K`, `W_V`
  are the whole point — they decide which hidden directions
  the next attention actually uses.
- Same tokens, same length, same steps for every variant.
  No length mismatch, no eviction — that is what makes this
  different from KaVa.

## The loss — Ranking 1

```
L_total = L_CE
        + alpha * L_KV_down
        + beta  * L_hidden
        + gamma * L_KL_logits
```

All teacher terms use stop-gradient. All downstream
projections use the frozen layer-12 weights, after RMSNorm,
**pre-RoPE** for Q and K.

### 1. Downstream KV term (the new part)

Run both hiddens through layer 12:

```
Q_s, K_s, V_s = W_Q, W_K, W_V ( RMSNorm(h_s) )   # pre-RoPE
Q_t, K_t, V_t = W_Q, W_K, W_V ( RMSNorm(h_t) )
```

Per head `i`, normalised MSE (Puzzle-style normalisation —
do not use unnormalised MSE, per-head norms vary ~10x and
one head would dominate):

```
L_Q = mean_i  ||Q_s_i - Q_t_i||^2 / ||Q_t_i||^2
L_K = mean_i  ||K_s_i - K_t_i||^2 / ||K_t_i||^2
L_V = mean_i  ||V_s_i - V_t_i||^2 / ||V_t_i||^2

L_KV_down = (L_Q + L_K + L_V) / 3
```

Why Q as well as K and V: KaVa matches only K and V,
because Q is not stored for future tokens. For block
replacement you need Q too — downstream Q decides what
the current token attends to. Match only K/V and Q can
drift while future-token KV looks good.

Why pre-RoPE: post-RoPE K is content plus position.
Matching it forces the student to learn rotation, not
content. Relations already include RoPE via `QK^T`;
raw K/V must be taken before it.

Why *downstream*, not same-layer: the KV of layers
8–11 is dead after replacement — nobody reads it.
What matters is the KV layer 12 will make *from* your
hidden, because layer 12's attention reads that.

Size check, from the earlier discussion: hidden is 896
numbers per token; KV per layer is 256 numbers
(2 heads x 64 dim x 2). KV loss is a smaller, re-weighted
target, not a bigger one.

### 2. Hidden term (protects the MLP)

```
L_hidden = ||h_s - h_t||^2 / ||h_t||^2
```

Keep it small. The MLP in layer 12 reads `h` directly,
not through KV. You can match KV perfectly and still be
wrong in the nullspace of `W_K` / `W_V`, and then the
MLP breaks. Hidden MSE alone is the baseline to beat,
not the contender — ResearchOS showed why: hidden MSE
0.020, cosine 0.929, but KL ~2200 and blank generation.
Low MSE, terrible function.

### 3. Logits KL term (global anchor)

```
L_KL_logits = KL( p_teacher || p_student )   # final logits, temperature 1
```

Run the full model with the student block plugged in,
teacher parts frozen, and match the final next-token
distribution. This is the only term that sees the end
of the model. Keep it as an anchor, not the whole loss.

### 4. CE term

Standard cross-entropy on real text, as in TinyBERT's
prediction loss. Keeps the student grounded in actual
next-token prediction while the distillation terms
shape *how* it gets there.

## Starting weights and the alpha sweep

There is no universal alpha — KaVa sweeps per model and
dataset, and its method is limited to small models. So
sweep it, do not guess it once.

Starting point (set so the KV gradient is roughly the
same size as the hidden gradient at step 0, then sweep):

```
alpha = 1.0    # L_KV_down
beta  = 0.1    # L_hidden — small, protective only
gamma = 1.0    # L_KL_logits
L_CE weight = 1.0
```

Sweep, one block only (layers 8–11), same data and steps:

| alpha | beta | gamma | What to watch |
|---|---|---|---|
| 0.1 | 0.1 | 1.0 | KV does nothing — does it look like hidden-only? |
| 1.0 | 0.1 | 1.0 | Starting point |
| 10 | 0.1 | 1.0 | KV dominates — does the MLP path break (perplexity up, KV MSE down)? |

Too high alpha and the student ignores the MLP path.
Too low and KV does nothing. The sweep *is* the answer
to "how much KV" — it is not a detail to fix in advance.

## Variants to train (same block, same tokens, same steps)

Train each once. Do not add terms one at a time across
different runs and then compare — that confounds the
comparison.

- **A. Hidden only** — `L_CE + L_hidden`. The baseline.
  This is TinyBERT / Puzzle-style. Expect low hidden MSE.
- **B. Downstream KV only** — `L_CE + L_KV_down`.
  Tests whether attention routing alone carries the block.
  If B collapses on perplexity, the MLP part was missing.
- **C. Combined (Ranking 1)** — the full formula above.
  My bet, from the mapping: C wins overall, B beats A
  on needle, C beats B on perplexity.
- **D. Relations (Ranking 2, fallback)** — KL on
  attention distribution `softmax(QK^T)` and on
  value-relations `VV^T` (MiniLM / MiniLMv2 style),
  plus attention-output MSE. Train D only if raw MSE
  in C proves brittle (scale / RoPE problems). D is
  more robust to scale and position, but loses absolute
  magnitude and costs more on CPU (O(n^2) per head).
  Do not start with D.
- **E. Random-projection control** — same size as KV,
  but replace `W_Q` / `W_K` / `W_V` with a fixed random
  projection. Same dimension, no downstream meaning.
  This is the control that makes the claim real.

## How to read the result (report all five)

For every variant, on the same eval set, report:

1. Hidden MSE (`h_s` vs `h_t`)
2. Downstream KV MSE (layer-12 Q/K/V)
3. KL of next-token distribution vs teacher
4. Perplexity
5. Needle accuracy (exact names / dates / numbers)

Decision rules:

- **C beats A on KL / perplexity / needle, even though
  C has *worse* hidden MSE than A** — that is the smoking
  gun. Hidden MSE was measuring the wrong thing: the
  student can have a bigger hidden error and a smaller
  functional error. That is the paper line: "for 4-to-1
  block distillation, downstream KV loss beats plain
  hidden MSE on perplexity and needle, even when its
  hidden MSE is worse."
- **E also beats A** — then it was not KV-specific.
  It was just "a smaller dimension is easier to
  optimise." The claim dies, honestly, and you stop
  there. Do not skip E.
- **B beats A on needle, C beats B overall** — attention
  was the bottleneck for this block; the MLP still
  matters, KV just matters more here.
- **D wins on needle but C wins on perplexity** — relations
  preserve routing better than values; raw values preserve
  scale better. Report both, do not force one winner.
- **All variants lose needle equally** — the loss is not
  the problem. The block itself loses facts, and the fix
  is token weighting (upweight factual tokens) or a
  different block, not a different loss.

## What not to do (failure modes from the mapping)

- Same-layer KV MSE (layers 8–11 themselves). Dead
  after replacement. Wasted work.
- Post-RoPE K matching. Wastes capacity learning rotation.
- Unnormalised MSE on raw K/V. One head dominates.
- KV alone with no hidden term. MLP nullspace breaks.
- Supervising all downstream layers at once. Adds noise
  and cost, gradients through frozen layers; KaVa found
  adding terms can destabilise (CODI loss set to 0 on
  MetaMathQA). Immediate downstream layer only first,
  final logits KL as the global anchor.
- Uniform token weighting if needle is the goal. Sink
  tokens and common words dominate; factual tokens get
  ignored. If C wins on perplexity but not needle, the
  next step is weighting by attention importance in
  layer 12, or upweighting factual tokens — not a
  bigger alpha.

## Claim, honestly scoped

You cannot claim "first KV loss ever." KaVa (ICLR 2026)
already did KV matching for latent reasoning, MiniLM
already did value relations. The claim, if C wins with
E as control, is narrow and real: "first downstream KV
loss for 4-to-1 block replacement, where KaVa did it
for latent CoT and MiniLM did it for relations only."

On its own, one small-model, one-block win is solid,
workshop / arXiv level — not major. It becomes solid
rather than just an ablation when it beats a proper
Theseus / Puzzle baseline on two models (Qwen 0.5B and
Llama 1B), on 2–3 blocks, with needle saved where
hidden MSE collapses. It becomes major only if KV loss
lets you do 4-to-1 across the whole model with under
1% drop where hidden MSE only manages 2-to-1, or needs
10x fewer tokens for the same result.

## Relation to the probe file

This replaces Stage 1, Angle 2 in
`partial-layer-distillation-probe-2026-12-10.md`
("MSE + KL on logits") with the exact downstream-KV
version above. Stage 0 is unchanged: skip test first,
then train only the winning angle, one block at a time,
sequentially (freeze the first replaced block, train
the next on the already-replaced model), with the
Theseus mix-in trick and a short joint fine-tune at
the end.
