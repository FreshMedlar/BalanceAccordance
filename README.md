# BalanceAccordance: Neuromodulated & Screened Orthogonal Reservoir Computing

A research suite exploring **gradient-free, biologically inspired Reservoir Computing (RC)** architectures that overcome the classic **Memory–Nonlinearity Trade-off** (Dambre et al., 2012) and circular-law eigenvalue damping without Backpropagation Through Time (BPTT).

---

## Architectures Included

### 1. Neuromodulated Plastic Reservoir (`neuromodulated_reservoir.py`)
- **Unsupervised Local Plasticity:** BCM sliding threshold selectivity, lateral anti-Hebbian decorrelation, and intrinsic homeostatic plasticity.
- **Three-Factor Dopaminergic Neuromodulation:** Synaptic eligibility traces modulated by scalar Reward Prediction Error (RPE) without BPTT.
- **Dynamic Structural Rewiring:** Activity-guided synapse pruning and synaptogenesis with periodic spectral radius re-anchoring.
- **Hierarchical & Multi-Timescale Extensions:** Log-spaced neuron-wise leaking rates (`leaking_rate=(0.05, 0.95)`) and `DeepNeuromodulatedReservoir` with input skip connections.

### 2. SONA: Screened Orthogonal Neuromodulated Associative Reservoir (`breakthrough_reservoir.py`)
A single-layer architecture combining:
- **Haar-Orthogonal Unitary Backbone ($Q \in O(N)$):** Eliminates passive eigenvalue damping.
- **Content-Based Screening Gate ($g(t)$):** Conditionally switches between lossless unitary rotation and nonlinear updates based on input salience.
- **Screened Bilinear Readout:** Decouples linear memory rotation from nonlinear polynomial expansion ($[1, u(t), x(t), x(t)^2]$).

### 3. Three Scaling Paths Beyond the Reservoir Wall
- **Path A — Hybrid SONA Attention (`path_a_hybrid_attention/`):** Interleaved SONA recurrent blocks + Screened Attention with an **Event-Triggered KV Cache** achieving **96.2%–97.0% KV cache compression**.
- **Path B — SONA Hopfield Associative Memory (`path_b_hopfield_buffer/`):** 100% gradient-free unitary reservoir paired with an external Continuous Modern Hopfield Memory Bank updated via in-place Hebbian delta rules. Achieves **0.3204 NRMSE** on NARMA-10 and **122 steps** autonomous VPT on Lorenz-63.
- **Path C — Multi-Head Prime-Phase Subspaces (`path_c_prime_phase_subspaces/`):** Single-layer block-diagonal orthogonal heads with mutually prime rotation periods (Chinese Remainder Theorem) to eliminate phase collisions, achieving **MC = 77.44 / 300** with **$O(N^2/H)$** step compute.

---

## Reports & Benchmarks

- [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) — Initial neuromodulated reservoir verification & numerical stability analysis.
- [`FRONTIER_COMPARISON_REPORT.md`](FRONTIER_COMPARISON_REPORT.md) — Confrontation against 2023–2026 frontier literature (Clark 2026, Gallicchio DeepESN, NGRC).
- [`PATHS_COMPARISON_REPORT.md`](PATHS_COMPARISON_REPORT.md) — Cross-path comparative evaluation of Path A, Path B, and Path C.
- [`benchmark_summary.md`](benchmark_summary.md) & [`benchmark_comparison.png`](benchmark_comparison.png) — Quantitative ablation summary.

---

## Quick Start

```bash
# Run unit tests for Neuromodulated Reservoir
python test_neuromodulated_reservoir.py

# Run full 7-model benchmark suite
python run_experiments.py

# Run Path A, B, and C test suites
python path_a_hybrid_attention/test_path_a.py
python path_b_hopfield_buffer/test_path_b.py
python path_c_prime_phase_subspaces/test_path_c.py
```
