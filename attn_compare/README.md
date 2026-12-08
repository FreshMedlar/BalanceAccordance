# attn_compare — Char-LM Head-to-Head (Previous Session Results)

Results from a prior session comparing reservoir/attention architectures on a
**char-level next-character prediction task** (lowercased TinyShakespeare, seq len 32,
~300k trainable params each, 60s wall-clock training each, Adam lr=1e-3, batch 256,
eval every 4s on fixed validation batches).

> These scripts were originally run from `/tmp/attn_compare/` (see `OUT` paths inside
> the scripts). They are archived here verbatim for reproducibility.

## Files

| File | Contents |
|------|----------|
| `compare.py`  | AERC (from `screening/att_res`) vs Path A Hybrid SONA Attention — baselines |
| `compare2.py` | Path A rerun, vectorized batched event-triggered screened attention |
| `compare3.py` | Path B (SONA-Hopfield) + Path C (Prime-Phase Subspaces) + OAERC variant |
| `compare4.py` | **OAERC-skip** (`class OAERCSkip`) — the new architecture from that session |
| `compare5.py` | OAERC-skip + Path A fusion (`class OAERCPathA`) |
| `history.json`| Full loss histories + final metrics for all 7 models |
| `loss_curves.png` | Train/test loss curves for all 7 models |
| `run*.log`    | Training logs per run |

## Architectures compared

- **AERC** — baseline attentional reservoir from `screening/att_res`
- **Path A / B / C** — the three scaling paths from this repo (`path_a/b/c_*`)
- **OAERC** — Orthogonal reservoir (frozen Haar-orthogonal Q, N=160, spectral radius 0.98,
  log-spaced per-neuron leaking rates α ∈ [0.2, 0.95]) + AERC state-attention head
- **OAERC-skip** — OAERC **plus a direct skip of the raw reservoir state `h` into the
  readout head**: `head([ro, h])` where `ro = W_att @ h` (`compare4.py:34`)
- **OAERC+PathA** — OAERC-skip plus Path A's salience gate + event-triggered memory of
  hidden states with screened retrieval; retrieved context `m(t)` appended: `head([ro, h, m])`

## Final results (60s training, test cross-entropy)

| Model | Params | Steps | Train loss | Test loss |
|-------|-------:|------:|-----------:|----------:|
| AERC | 297,399 | 4184 | 1.5929 | 1.7851 |
| Path A | 292,620 | 203 | 2.0396 | 2.0628 |
| Path B | 298,559 | 1406 | 1.8945 | 1.9746 |
| Path C | 298,559 | 3944 | 1.6552 | 1.8138 |
| OAERC | 298,647 | 2532 | 1.6371 | 1.7921 |
| **OAERC-skip** | **280,619** | **1896** | **1.6070** | **1.7567** |
| OAERC+PathA | 308,907 | 822 | 1.7287 | 1.8678 |

## Takeaways

1. **OAERC-skip is the best model** — lowest test loss (1.7567) with the *fewest*
   parameters (280k). Concatenating the raw orthogonal reservoir state directly into
   the readout head beats the attention-only readout.
2. Adding Path A's event-triggered memory on top (**OAERC+PathA**) made things
   *worse* (1.8678): at seq len 32 there are too few salient events per sequence to
   be useful, and the extra parameters dilute the 60s training budget.
3. Path A's event-triggered KV cache is optimized for long contexts, not seq=32 —
   it underperforms here (2.0628) but showed 96%+ cache compression in the long-sequence
   benchmarks in `PATHS_COMPARISON_REPORT.md`.
