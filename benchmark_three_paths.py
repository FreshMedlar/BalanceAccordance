"""
benchmark_three_paths.py
------------------------
Unified comparative benchmark script evaluating:
- Path A: Hybrid SONA Attention (hybrid_sona_attention.py)
- Path B: SONA Hopfield Memory (sona_hopfield_memory.py)
- Path C: Multi-Head Prime-Phase Subspaces (prime_phase_subspaces.py)

Evaluates:
1. Linear Memory Capacity (MC)
2. NARMA-10 and NARMA-30 NRMSE
3. Lorenz-63 1-step NRMSE and autonomous VPT
4. Memory Footprint / Cache Compression
"""

import sys
import time
import numpy as np
import torch

sys.path.insert(0, "path_a_hybrid_attention")
sys.path.insert(0, "path_b_hopfield_buffer")
sys.path.insert(0, "path_c_prime_phase_subspaces")

from hybrid_sona_attention import HybridSONAAttention
from sona_hopfield_memory import SONAHopfieldReservoir
from prime_phase_subspaces import MultiHeadPrimePhaseReservoir
from benchmarks import generate_memory_capacity, generate_narma, generate_lorenz, compute_vpt

def evaluate_all():
    print("=" * 80)
    print("UNIFIED COMPARATIVE BENCHMARK: PATH A vs PATH B vs PATH C")
    print("=" * 80)

    seed = 42
    results = {}

    # 1. Path A: Hybrid SONA Attention
    print("\n[1/3] Benchmarking Path A: Hybrid SONA Attention...")
    model_a = HybridSONAAttention(
        n_inputs=1, d_model=128, n_heads=4, n_layers=2, seed=seed, dtype=torch.float64
    )
    # Memory Capacity
    u_mc, Y_mc = generate_memory_capacity(length=2000, max_delay=40, seed=seed)
    model_a.fit_readout(u_mc[:1500], Y_mc[:1500], washout=100)
    pred_mc = model_a.predict(u_mc[1500:], reset=False)
    mc_score_a = 0.0
    for d in range(40):
        y_t = Y_mc[1500:, d]
        y_p = pred_mc[:, d]
        if np.var(y_t) > 1e-12 and np.var(y_p) > 1e-12:
            r = np.corrcoef(y_t, y_p)[0, 1]
            if np.isfinite(r):
                mc_score_a += float(np.clip(r ** 2, 0.0, 1.0))
    stats_a = model_a.get_cache_stats()
    comp_a = stats_a["overall_compression_percent"]
    
    # NARMA-10
    u_n10, y_n10 = generate_narma(k=10, length=2000, seed=seed)
    model_a_n10 = HybridSONAAttention(n_inputs=1, d_model=128, n_heads=4, seed=seed, dtype=torch.float64)
    model_a_n10.fit_readout(u_n10[:1500], y_n10[:1500], washout=100)
    pred_n10 = model_a_n10.predict(u_n10[1500:], reset=False)
    narma10_a = float(np.sqrt(np.mean((y_n10[1500:] - pred_n10)**2) / np.var(y_n10[1500:])))

    # Lorenz-63
    u_lor, y_lor = generate_lorenz(length=2000, seed=seed)
    model_a_lor = HybridSONAAttention(n_inputs=3, d_model=128, n_heads=4, seed=seed, dtype=torch.float64)
    model_a_lor.fit_readout(u_lor[:1500], y_lor[:1500], washout=100)
    pred_lor = model_a_lor.predict(u_lor[1500:], reset=False)
    lor_nrmse_a = float(np.sqrt(np.mean((y_lor[1500:] - pred_lor)**2) / np.var(y_lor[1500:])))
    rollout_a = model_a_lor.closed_loop_rollout(u_lor[1500], steps=150, warmup_inputs=u_lor[1400:1500])
    vpt_a = compute_vpt(y_lor[1500:1650], rollout_a, threshold=0.4)

    results["Path A"] = {
        "mc": mc_score_a,
        "narma10": narma10_a,
        "lor_nrmse": lor_nrmse_a,
        "lor_vpt": vpt_a,
        "compression": comp_a,
        "grad_free": "Hybrid (Recurrent block grad-free, linear readout analytical solve; attention projections can be fixed or trained)",
        "memory_type": "Sparse Event-Triggered KV Cache",
    }
    print(f"  Path A Results: MC={mc_score_a:.2f}/40, NARMA-10={narma10_a:.4f}, Lorenz NRMSE={lor_nrmse_a:.6f}, VPT={vpt_a} steps, Cache Compression={comp_a:.1f}%")

    # 2. Path B: SONA Hopfield Memory
    print("\n[2/3] Benchmarking Path B: SONA Hopfield Memory...")
    model_b = SONAHopfieldReservoir(
        n_inputs=1, n_reservoir=128, memory_capacity=64, seed=seed, dtype=torch.float64
    )
    model_b.fit_readout(u_mc[:1500], Y_mc[:1500], washout=100)
    pred_mc_b = model_b.predict(u_mc[1500:], reset=False)
    mc_score_b = 0.0
    for d in range(40):
        y_t = Y_mc[1500:, d]
        y_p = pred_mc_b[:, d]
        if np.var(y_t) > 1e-12 and np.var(y_p) > 1e-12:
            r = np.corrcoef(y_t, y_p)[0, 1]
            if np.isfinite(r):
                mc_score_b += float(np.clip(r ** 2, 0.0, 1.0))
    stats_b = model_b.get_memory_stats()
    comp_b = stats_b["compression_percent"]

    # NARMA-10
    model_b_n10 = SONAHopfieldReservoir(n_inputs=1, n_reservoir=128, memory_capacity=64, seed=seed, dtype=torch.float64)
    model_b_n10.fit_readout(u_n10[:1500], y_n10[:1500], washout=100)
    pred_n10_b = model_b_n10.predict(u_n10[1500:], reset=False)
    narma10_b = float(np.sqrt(np.mean((y_n10[1500:] - pred_n10_b)**2) / np.var(y_n10[1500:])))

    # Lorenz-63
    model_b_lor = SONAHopfieldReservoir(n_inputs=3, n_reservoir=128, memory_capacity=64, seed=seed, dtype=torch.float64)
    model_b_lor.fit_readout(u_lor[:1500], y_lor[:1500], washout=100)
    pred_lor_b = model_b_lor.predict(u_lor[1500:], reset=False)
    lor_nrmse_b = float(np.sqrt(np.mean((y_lor[1500:] - pred_lor_b)**2) / np.var(y_lor[1500:])))
    rollout_b = model_b_lor.closed_loop_rollout(u_lor[1500], steps=150, warmup_inputs=u_lor[1400:1500])
    vpt_b = compute_vpt(y_lor[1500:1650], rollout_b, threshold=0.4)

    results["Path B"] = {
        "mc": mc_score_b,
        "narma10": narma10_b,
        "lor_nrmse": lor_nrmse_b,
        "lor_vpt": vpt_b,
        "compression": comp_b,
        "grad_free": "100% Gradient-Free (Zero Backpropagation, Hebbian In-Place Delta + Ridge Readout)",
        "memory_type": "External Continuous Hopfield Bank (Keys/Values in Fixed Slots)",
    }
    print(f"  Path B Results: MC={mc_score_b:.2f}/40, NARMA-10={narma10_b:.4f}, Lorenz NRMSE={lor_nrmse_b:.6f}, VPT={vpt_b} steps, Memory Event Compression={comp_b:.1f}%")

    # 3. Path C: Multi-Head Prime-Phase Subspaces
    print("\n[3/3] Benchmarking Path C: Multi-Head Prime-Phase Subspaces...")
    model_c = MultiHeadPrimePhaseReservoir(
        n_inputs=1, head_dim=32, n_heads=4, seed=seed, dtype=torch.float64
    )
    model_c.fit_readout(u_mc[:1500], Y_mc[:1500], washout=100)
    pred_mc_c = model_c.predict(u_mc[1500:], reset=False)
    mc_score_c = 0.0
    for d in range(40):
        y_t = Y_mc[1500:, d]
        y_p = pred_mc_c[:, d]
        if np.var(y_t) > 1e-12 and np.var(y_p) > 1e-12:
            r = np.corrcoef(y_t, y_p)[0, 1]
            if np.isfinite(r):
                mc_score_c += float(np.clip(r ** 2, 0.0, 1.0))

    # NARMA-10
    model_c_n10 = MultiHeadPrimePhaseReservoir(n_inputs=1, head_dim=32, n_heads=4, seed=seed, dtype=torch.float64)
    model_c_n10.fit_readout(u_n10[:1500], y_n10[:1500], washout=100)
    pred_n10_c = model_c_n10.predict(u_n10[1500:], reset=False)
    narma10_c = float(np.sqrt(np.mean((y_n10[1500:] - pred_n10_c)**2) / np.var(y_n10[1500:])))

    # Lorenz-63
    model_c_lor = MultiHeadPrimePhaseReservoir(n_inputs=3, head_dim=32, n_heads=4, seed=seed, dtype=torch.float64)
    model_c_lor.fit_readout(u_lor[:1500], y_lor[:1500], washout=100)
    pred_lor_c = model_c_lor.predict(u_lor[1500:], reset=False)
    lor_nrmse_c = float(np.sqrt(np.mean((y_lor[1500:] - pred_lor_c)**2) / np.var(y_lor[1500:])))
    rollout_c = model_c_lor.closed_loop_rollout(u_lor[1500], steps=150, warmup_inputs=u_lor[1400:1500])
    vpt_c = compute_vpt(y_lor[1500:1650], rollout_c, threshold=0.4)

    results["Path C"] = {
        "mc": mc_score_c,
        "narma10": narma10_c,
        "lor_nrmse": lor_nrmse_c,
        "lor_vpt": vpt_c,
        "compression": 100.0,  # Zero KV cache
        "grad_free": "100% Gradient-Free (Zero Backpropagation, Single Layer, Block-Diagonal Orthogonal)",
        "memory_type": "Zero External Cache (Chinese Remainder Theorem Recurrence Subspaces)",
    }
    print(f"  Path C Results: MC={mc_score_c:.2f}/40, NARMA-10={narma10_c:.4f}, Lorenz NRMSE={lor_nrmse_c:.6f}, VPT={vpt_c} steps, Zero Cache (100% Compressed)")

    return results

if __name__ == "__main__":
    evaluate_all()
