#!/usr/bin/env python3
"""
run_experiments.py
------------------
Ablation experiment runner comparing:
1. Baseline Fixed ESN
2. Reservoir + Unsupervised Local Plasticity (BCM + Anti-Hebbian + IP)
3. Reservoir + Local Plasticity + Dopamine Neuromodulation
4. Reservoir + Full Suite (Local Plasticity + Dopamine + Dynamic Structural Rewiring)

Evaluated across standard reservoir computing benchmarks:
- Information Memory Capacity (MC)
- NARMA10 & NARMA30
- Mackey-Glass chaotic time-series (1-step prediction & autonomous rollout)
- Lorenz-63 3D chaotic attractor (1-step prediction & autonomous rollout)

Usage:
    /home/medlar/Projects/.venv/bin/python run_experiments.py
    /home/medlar/Projects/.venv/bin/python run_experiments.py --quick
"""

import os
import sys
import argparse
import time
import json
from typing import Dict, Any, List

import numpy as np
import torch

from benchmarks import (
    BaselineESN,
    generate_memory_capacity,
    generate_narma,
    generate_mackey_glass,
    generate_lorenz,
    compute_nrmse,
    compute_nmse,
    compute_memory_capacity,
    compute_vpt,
    compute_attractor_divergence,
    evaluate_memory_capacity_benchmark,
    evaluate_narma_benchmark,
    evaluate_mackey_glass_benchmark,
    evaluate_lorenz_benchmark,
)
from neuromodulated_reservoir import NeuromodulatedReservoir, DeepNeuromodulatedReservoir


def get_ablation_factories(
    reservoir_size: int = 300,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Define the benchmark model configurations including Frontier SOTA and Hierarchical/Multi-Timescale models."""
    return {
        "Baseline Fixed ESN": lambda n_inputs=1, n_reservoir=reservoir_size, n_outputs=1, **kw: NeuromodulatedReservoir(
            n_inputs=n_inputs,
            n_reservoir=n_reservoir,
            n_outputs=n_outputs,
            spectral_radius=kw.get("spectral_radius", 0.95),
            leaking_rate=kw.get("leaking_rate", 0.8),
            input_scaling=kw.get("input_scaling", 0.5),
            bias_scaling=kw.get("bias_scaling", 0.1),
            enable_plasticity=False,
            enable_dopamine=False,
            enable_rewiring=False,
            dtype=kw.get("dtype", torch.float32),
            seed=kw.get("seed", seed),
            device=device,
        ),
        "Reservoir + Local Plasticity": lambda n_inputs=1, n_reservoir=reservoir_size, n_outputs=1, **kw: NeuromodulatedReservoir(
            n_inputs=n_inputs,
            n_reservoir=n_reservoir,
            n_outputs=n_outputs,
            spectral_radius=kw.get("spectral_radius", 0.95),
            leaking_rate=kw.get("leaking_rate", 0.8),
            input_scaling=kw.get("input_scaling", 0.5),
            bias_scaling=kw.get("bias_scaling", 0.1),
            enable_plasticity=True,
            enable_dopamine=False,
            enable_rewiring=False,
            dtype=kw.get("dtype", torch.float32),
            seed=kw.get("seed", seed),
            device=device,
        ),
        "Reservoir + Plasticity + Dopamine": lambda n_inputs=1, n_reservoir=reservoir_size, n_outputs=1, **kw: NeuromodulatedReservoir(
            n_inputs=n_inputs,
            n_reservoir=n_reservoir,
            n_outputs=n_outputs,
            spectral_radius=kw.get("spectral_radius", 0.95),
            leaking_rate=kw.get("leaking_rate", 0.8),
            input_scaling=kw.get("input_scaling", 0.5),
            bias_scaling=kw.get("bias_scaling", 0.1),
            enable_plasticity=True,
            enable_dopamine=True,
            enable_rewiring=False,
            dtype=kw.get("dtype", torch.float32),
            seed=kw.get("seed", seed),
            device=device,
        ),
        "Reservoir + Full Suite (Rewiring)": lambda n_inputs=1, n_reservoir=reservoir_size, n_outputs=1, **kw: NeuromodulatedReservoir(
            n_inputs=n_inputs,
            n_reservoir=n_reservoir,
            n_outputs=n_outputs,
            spectral_radius=kw.get("spectral_radius", 0.95),
            leaking_rate=kw.get("leaking_rate", 0.8),
            input_scaling=kw.get("input_scaling", 0.5),
            bias_scaling=kw.get("bias_scaling", 0.1),
            enable_plasticity=True,
            enable_dopamine=True,
            enable_rewiring=True,
            dtype=kw.get("dtype", torch.float32),
            seed=kw.get("seed", seed),
            device=device,
        ),
        "Heterogeneous Timescales Reservoir": lambda n_inputs=1, n_reservoir=reservoir_size, n_outputs=1, **kw: NeuromodulatedReservoir(
            n_inputs=n_inputs,
            n_reservoir=n_reservoir,
            n_outputs=n_outputs,
            spectral_radius=kw.get("spectral_radius", 0.95),
            leaking_rate=(max(0.1, kw.get("leaking_rate", 0.8) * 0.75), min(0.99, kw.get("leaking_rate", 0.8) * 1.25)),
            input_scaling=kw.get("input_scaling", 0.5),
            bias_scaling=kw.get("bias_scaling", 0.1),
            enable_plasticity=True,
            enable_dopamine=True,
            enable_rewiring=True,
            dtype=kw.get("dtype", torch.float32),
            seed=kw.get("seed", seed),
            device=device,
        ),
        "Hierarchical DeepESN (Skip-Connected)": lambda n_inputs=1, n_reservoir=reservoir_size, n_outputs=1, **kw: DeepNeuromodulatedReservoir(
            n_inputs=n_inputs,
            layer_sizes=(reservoir_size // 3, reservoir_size // 3, reservoir_size - 2 * (reservoir_size // 3)),
            leaking_rates=(0.9, 0.5, 0.2),
            spectral_radii=(0.8, 0.95, 0.99),
            n_outputs=n_outputs,
            sigma_inter=0.1,
            input_scaling=kw.get("input_scaling", 0.5),
            bias_scaling=kw.get("bias_scaling", 0.1),
            enable_plasticity=False,
            enable_dopamine=False,
            enable_rewiring=False,
            dtype=kw.get("dtype", torch.float32),
            seed=kw.get("seed", seed),
            device=device,
        ),
        "Frontier Neuromodulated Reservoir": lambda n_inputs=1, n_reservoir=reservoir_size, n_outputs=1, **kw: NeuromodulatedReservoir(
            n_inputs=n_inputs,
            n_reservoir=n_reservoir,
            n_outputs=n_outputs,
            spectral_radius=kw.get("spectral_radius", 0.95),
            leaking_rate=kw.get("leaking_rate", 0.8),
            input_scaling=kw.get("input_scaling", 0.5),
            bias_scaling=kw.get("bias_scaling", 0.1),
            enable_plasticity=True,
            enable_dopamine=True,
            enable_rewiring=True,
            coupling_type="critical_orthogonal",
            dynamic_gain_control=True,
            normalize_inputs=True,
            quadratic_features=True,
            dtype=kw.get("dtype", torch.float32),
            seed=kw.get("seed", seed),
            device=device,
        ),
    }


def run_full_benchmark_suite(
    reservoir_size: int = 300,
    data_len: int = 4000,
    max_delay: int = 80,
    seed: int = 42,
    device: str = "cpu",
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Execute all benchmark evaluations across all ablations.
    """
    factories = get_ablation_factories(reservoir_size=reservoir_size, seed=seed, device=device)
    all_results: Dict[str, Dict[str, Any]] = {}

    print("=" * 80)
    print(f"RUNNING RESERVOIR BENCHMARK SUITE (N={reservoir_size}, Seed={seed})")
    print("=" * 80)

    for model_name, factory in factories.items():
        print(f"\nEvaluating Model: [{model_name}]...")
        t_start = time.time()
        model_results = {}

        # 1. Memory Capacity Benchmark
        print("  -> Running Information Memory Capacity (MC)...", end="", flush=True)
        t0 = time.time()
        mc_res = evaluate_memory_capacity_benchmark(
            factory,
            reservoir_size=reservoir_size,
            max_delay=max_delay,
            data_len=data_len,
            washout=200,
            seed=seed,
        )
        t_mc = time.time() - t0
        print(f" MC = {mc_res['mc_score']:.2f} ({mc_res['mc_ratio']*100:.1f}%) [{t_mc:.2f}s]")
        model_results["mc"] = {
            "mc_score": float(mc_res["mc_score"]),
            "mc_ratio": float(mc_res["mc_ratio"]),
            "mc_profile": [float(x) for x in mc_res["mc_profile"][:30]],
            "time_sec": t_mc,
        }

        # 2. NARMA-10 Benchmark
        print("  -> Running NARMA-10 Benchmark...", end="", flush=True)
        t0 = time.time()
        narma10_res = evaluate_narma_benchmark(
            factory,
            k=10,
            reservoir_size=reservoir_size,
            data_len=data_len,
            washout=200,
            seed=seed,
        )
        t_n10 = time.time() - t0
        print(f" NRMSE = {narma10_res['nrmse']:.4f} [{t_n10:.2f}s]")
        model_results["narma10"] = {
            "nrmse": float(narma10_res["nrmse"]),
            "nmse": float(narma10_res["nmse"]),
            "time_sec": t_n10,
        }

        # 3. NARMA-30 Benchmark
        print("  -> Running NARMA-30 Benchmark...", end="", flush=True)
        t0 = time.time()
        narma30_res = evaluate_narma_benchmark(
            factory,
            k=30,
            reservoir_size=reservoir_size,
            data_len=data_len,
            washout=200,
            seed=seed,
        )
        t_n30 = time.time() - t0
        print(f" NRMSE = {narma30_res['nrmse']:.4f} [{t_n30:.2f}s]")
        model_results["narma30"] = {
            "nrmse": float(narma30_res["nrmse"]),
            "nmse": float(narma30_res["nmse"]),
            "time_sec": t_n30,
        }

        # 4. Mackey-Glass Benchmark
        print("  -> Running Mackey-Glass (tau=17) Benchmark...", end="", flush=True)
        t0 = time.time()
        mg_res = evaluate_mackey_glass_benchmark(
            factory,
            reservoir_size=reservoir_size,
            data_len=data_len,
            tau=17.0,
            washout=200,
            seed=seed,
        )
        t_mg = time.time() - t0
        print(f" 1-Step NRMSE = {mg_res['nrmse']:.6f} | Auto VPT = {mg_res['autonomous_vpt']} steps [{t_mg:.2f}s]")
        model_results["mackey_glass"] = {
            "nrmse_1step": float(mg_res["nrmse"]),
            "vpt_autonomous": int(mg_res["autonomous_vpt"]),
            "nrmse_autonomous": float(mg_res["autonomous_nrmse"]),
            "attractor_stable": bool(mg_res["attractor_stability"]["is_stable"]),
            "time_sec": t_mg,
        }

        # 5. Lorenz-63 Benchmark
        print("  -> Running Lorenz-63 3D Attractor Benchmark...", end="", flush=True)
        t0 = time.time()
        lorenz_res = evaluate_lorenz_benchmark(
            factory,
            reservoir_size=reservoir_size,
            data_len=data_len,
            washout=200,
            seed=seed,
        )
        t_lor = time.time() - t0
        print(f" 1-Step NRMSE = {lorenz_res['nrmse']:.6f} | Auto VPT = {lorenz_res['autonomous_vpt']} steps [{t_lor:.2f}s]")
        model_results["lorenz63"] = {
            "nrmse_1step": float(lorenz_res["nrmse"]),
            "vpt_autonomous": int(lorenz_res["autonomous_vpt"]),
            "nrmse_autonomous": float(lorenz_res["autonomous_nrmse"]),
            "attractor_stable": bool(lorenz_res["attractor_stability"]["is_stable"]),
            "time_sec": t_lor,
        }

        total_time = time.time() - t_start
        model_results["total_time_sec"] = total_time
        all_results[model_name] = model_results

    return all_results


def print_comparison_table(results: Dict[str, Dict[str, Any]], reservoir_size: int = 300) -> str:
    """Print and return a formatted markdown comparison table."""
    headers = [
        "Architecture / Ablation",
        "MC Score (N)",
        "NARMA-10 (NRMSE)",
        "NARMA-30 (NRMSE)",
        "MG-17 1-Step (NRMSE)",
        "MG-17 Auto VPT",
        "Lorenz 1-Step (NRMSE)",
        "Lorenz Auto VPT",
    ]

    rows = []
    base_res = results.get("Baseline Fixed ESN", {})

    for name, r in results.items():
        mc_s = f"{r['mc']['mc_score']:.2f}"
        n10_s = f"{r['narma10']['nrmse']:.4f}"
        n30_s = f"{r['narma30']['nrmse']:.4f}"
        mg_s = f"{r['mackey_glass']['nrmse_1step']:.6f}"
        mg_vpt = f"{r['mackey_glass']['vpt_autonomous']} steps"
        lor_s = f"{r['lorenz63']['nrmse_1step']:.6f}"
        lor_vpt = f"{r['lorenz63']['vpt_autonomous']} steps"

        rows.append([name, mc_s, n10_s, n30_s, mg_s, mg_vpt, lor_s, lor_vpt])

    col_widths = [max(len(row[i]) for row in [headers] + rows) for i in range(len(headers))]

    header_line = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    separator_line = "|-" + "-|-".join("-" * col_widths[i] for i in range(len(headers))) + "-|"
    data_lines = ["| " + " | ".join(val.ljust(col_widths[i]) for i, val in enumerate(row)) + " |" for row in rows]

    table_md = "\n".join([header_line, separator_line] + data_lines)
    print("\n" + "=" * 90)
    print("FINAL BENCHMARK COMPARISON TABLE")
    print("=" * 90)
    print(table_md)
    print("=" * 90 + "\n")
    return table_md


def plot_results(results: Dict[str, Dict[str, Any]], output_path: str = "benchmark_comparison.png"):
    """Generate high-contrast diagnostic comparison chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(results.keys())
    short_map = {
        "Baseline Fixed ESN": "Baseline",
        "Reservoir + Local Plasticity": "+Plast",
        "Reservoir + Plasticity + Dopamine": "+Plast+Dopa",
        "Reservoir + Full Suite (Rewiring)": "Full Suite",
        "Heterogeneous Timescales Reservoir": "Hetero-Time",
        "Hierarchical DeepESN (Skip-Connected)": "DeepESN",
        "Frontier Neuromodulated Reservoir": "Frontier SOTA",
    }
    short_names = [short_map.get(m, m) for m in models]

    narma10 = [results[m]["narma10"]["nrmse"] for m in models]
    narma30 = [results[m]["narma30"]["nrmse"] for m in models]
    mc_scores = [results[m]["mc"]["mc_score"] for m in models]
    mg_vpt = [results[m]["mackey_glass"]["vpt_autonomous"] for m in models]
    lor_vpt = [results[m]["lorenz63"]["vpt_autonomous"] for m in models]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.patch.set_facecolor("#12141a")

    for ax in axes.flat:
        ax.set_facecolor("#1a1d24")
        ax.tick_params(colors="#c0c6d0")
        for spine in ax.spines.values():
            spine.set_color("#3a4050")

    # 1. NARMA Error (Lower is better)
    ax1 = axes[0, 0]
    x = np.arange(len(short_names))
    width = 0.35
    ax1.bar(x - width/2, narma10, width, label="NARMA-10", color="#4e9af1")
    ax1.bar(x + width/2, narma30, width, label="NARMA-30", color="#f15b4e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, color="#c0c6d0", fontweight="bold")
    ax1.set_ylabel("NRMSE (Lower is better)", color="#c0c6d0")
    ax1.set_title("NARMA Nonlinear Memory Error", color="#e0e6ed", fontweight="bold")
    ax1.legend(facecolor="#222630", edgecolor="#3a4050", labelcolor="#c0c6d0")
    ax1.grid(True, linestyle="--", alpha=0.3, color="#505868")

    # 2. Memory Capacity (Higher is better)
    ax2 = axes[0, 1]
    ax2.bar(short_names, mc_scores, color="#34d399", width=0.5)
    ax2.set_ylabel("Total MC Score (Higher is better)", color="#c0c6d0")
    ax2.set_title("Linear Memory Capacity (Jaeger)", color="#e0e6ed", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.3, color="#505868")

    # 3. Mackey-Glass Rollout VPT (Higher is better)
    ax3 = axes[1, 0]
    ax3.bar(short_names, mg_vpt, color="#fbbf24", width=0.5)
    ax3.set_ylabel("Valid Prediction Steps (VPT)", color="#c0c6d0")
    ax3.set_title("Mackey-Glass Autonomous Rollout VPT", color="#e0e6ed", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.3, color="#505868")

    # 4. Lorenz-63 Rollout VPT (Higher is better)
    ax4 = axes[1, 1]
    ax4.bar(short_names, lor_vpt, color="#a78bfa", width=0.5)
    ax4.set_ylabel("Valid Prediction Steps (VPT)", color="#c0c6d0")
    ax4.set_title("Lorenz-63 Autonomous Rollout VPT", color="#e0e6ed", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.3, color="#505868")

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Comparison plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Neuromodulated Reservoir Benchmark Runner")
    parser.add_argument("--quick", action="store_true", help="Run rapid smoke benchmark (data_len=1500)")
    parser.add_argument("--reservoir-size", type=int, default=300, help="Reservoir neuron count N (default: 300)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output-json", type=str, default="benchmark_results.json", help="Path for JSON results")
    parser.add_argument("--output-md", type=str, default="benchmark_summary.md", help="Path for Markdown summary")
    parser.add_argument("--plot", action="store_true", default=True, help="Generate comparison figure")
    args = parser.parse_args()

    data_len = 1500 if args.quick else 4000
    max_delay = 50 if args.quick else 80

    results = run_full_benchmark_suite(
        reservoir_size=args.reservoir_size,
        data_len=data_len,
        max_delay=max_delay,
        seed=args.seed,
    )

    table_md = print_comparison_table(results, reservoir_size=args.reservoir_size)

    # Save JSON results
    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Full structured results saved to: {args.output_json}")

    # Save Markdown summary
    with open(args.output_md, "w") as f:
        f.write("# Reservoir Computing Benchmark Suite — Ablation Summary\n\n")
        f.write(f"- Reservoir Size: N = {args.reservoir_size}\n")
        f.write(f"- Data Length: T = {data_len}\n")
        f.write(f"- Seed: {args.seed}\n\n")
        f.write(table_md)
        f.write("\n")
    print(f"Summary markdown table saved to: {args.output_md}")

    # Plot
    if args.plot:
        try:
            plot_results(results, "benchmark_comparison.png")
        except Exception as e:
            print(f"Plotting failed: {e}")


if __name__ == "__main__":
    main()
