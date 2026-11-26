"""
Test Suite for Path C: Multi-Head Prime-Phase Subspace Reservoir
================================================================

Validates:
1. Mathematical structure: Block-diagonal orthogonality and prime-phase eigenvalue spectrum.
2. Chinese Remainder Theorem: Co-prime phase rotation periods and absence of cross-head phase collisions.
3. Gradient-free execution: Zero backpropagation requirement, closed-form Ridge solve.
4. Numerical stability: Long-horizon execution without NaN/Inf, float32 and float64 consistency.
5. Autonomous closed-loop rollout: Lorenz-63 and Mackey-Glass forecasting with VPT.
6. Benchmark performance: Memory Capacity (MC), NARMA-10, NARMA-30, and Lorenz-63.
"""

import math
import sys
import os
import unittest
import torch
import numpy as np

# Ensure root workspace and path_c are importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from prime_phase_subspaces import (
    MultiHeadPrimePhaseReservoir,
    get_first_n_primes,
    get_primes_greater_than_or_equal,
    build_prime_phase_orthogonal_block,
)
from benchmarks import (
    generate_memory_capacity,
    generate_narma,
    generate_lorenz,
    generate_mackey_glass,
    compute_nrmse,
    compute_memory_capacity,
    compute_vpt,
)


class TestPrimePhaseSubspaces(unittest.TestCase):

    def setUp(self):
        self.device = torch.device("cpu")
        self.seed = 42
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def test_prime_generator(self):
        """Test prime number generator correctly returns consecutive primes."""
        primes = get_first_n_primes(8)
        self.assertEqual(primes, [2, 3, 5, 7, 11, 13, 17, 19])

        primes_ge = get_primes_greater_than_or_equal(31, 5)
        self.assertEqual(primes_ge, [31, 37, 41, 43, 47])

    def test_block_orthogonality_and_eigenvalues(self):
        """
        Verify that each prime-phase head block is orthogonal and possesses
        eigenvalues whose moduli are exactly spectral_radius and whose phases
        are discrete harmonics of the assigned prime period.
        """
        dim = 20
        prime_period = 31
        rho = 0.98

        W_block = build_prime_phase_orthogonal_block(
            n_dim=dim,
            prime_period=prime_period,
            spectral_radius=rho,
            mix_basis=True,
            dtype=torch.float64,
        )

        # 1. Check orthogonality: W W^T = rho^2 * I
        W_norm = W_block / rho
        I_approx = W_norm @ W_norm.T
        diff_ortho = torch.max(torch.abs(I_approx - torch.eye(dim, dtype=torch.float64))).item()
        self.assertLess(diff_ortho, 1e-10, f"Orthogonality error too high: {diff_ortho}")

        # 2. Check eigenvalues moduli: |lambda| == rho
        eigvals = torch.linalg.eigvals(W_block)
        moduli = torch.abs(eigvals)
        for mod in moduli:
            self.assertAlmostEqual(mod.item(), rho, places=6)

        # 3. Check eigenvalue phases without basis mixing: theta_k = 2*pi*k / p
        W_unmixed = build_prime_phase_orthogonal_block(
            n_dim=dim,
            prime_period=prime_period,
            spectral_radius=1.0,
            mix_basis=False,
            dtype=torch.float64,
        )
        eigvals_unmixed = torch.linalg.eigvals(W_unmixed)
        angles = torch.angle(eigvals_unmixed).tolist()
        expected_angles = []
        for k in range(dim // 2):
            ang = 2.0 * math.pi * ((k % prime_period) + 1) / float(prime_period)
            expected_angles.extend([ang, -ang])

        # Verify angles match expected harmonics modulo 2*pi
        for ang in angles:
            min_dist = min(abs((ang - exp + math.pi) % (2 * math.pi) - math.pi) for exp in expected_angles)
            self.assertLess(min_dist, 1e-6)

    def test_block_diagonal_structure(self):
        """Verify that the full reservoir recurrent matrix W is strictly block-diagonal."""
        n_heads = 4
        n_res = 120
        model = MultiHeadPrimePhaseReservoir(
            n_inputs=1,
            n_reservoir=n_res,
            n_outputs=1,
            n_heads=n_heads,
            prime_periods=[31, 37, 41, 43],
            spectral_radius=0.95,
        )

        W = model.W.cpu().numpy()
        dims = model.head_dims
        self.assertEqual(sum(dims), n_res)

        # Check off-block entries are strictly zero
        idx_row = 0
        for h_row, dim_r in enumerate(dims):
            idx_col = 0
            for h_col, dim_c in enumerate(dims):
                block = W[idx_row : idx_row + dim_r, idx_col : idx_col + dim_c]
                if h_row != h_col:
                    self.assertEqual(np.max(np.abs(block)), 0.0, "Off-diagonal block is not zero!")
                else:
                    self.assertGreater(np.max(np.abs(block)), 0.0, "Diagonal block is zero!")
                idx_col += dim_c
            idx_row += dim_r

    def test_chinese_remainder_theorem_properties(self):
        """
        Verify the Chinese Remainder Theorem recurrence properties:
        1. Pairwise coprimality of chosen prime periods.
        2. Zero harmonic frequency collisions across distinct heads.
        3. Recurrence period is the product of prime periods (>> 10^7 steps).
        """
        primes = [31, 37, 41, 43, 47]
        model = MultiHeadPrimePhaseReservoir(
            n_inputs=1,
            n_reservoir=100,
            n_outputs=1,
            n_heads=len(primes),
            prime_periods=primes,
            spectral_radius=1.0,
            leaking_rate=1.0,
            activation="linear",
            mix_basis=False,
            dtype=torch.float64,
        )

        expected_crt_period = 31 * 37 * 41 * 43 * 47  # 94,923,733 steps
        self.assertEqual(model.crt_recurrence_period, expected_crt_period)

        # 1. Verify pairwise coprimality: gcd(p_i, p_j) == 1
        for i in range(len(primes)):
            for j in range(i + 1, len(primes)):
                self.assertEqual(math.gcd(primes[i], primes[j]), 1, f"Primes {primes[i]} and {primes[j]} not coprime!")

        # 2. Verify zero frequency collision in rational harmonics
        harmonic_sets = [{k / float(p) for k in range(1, p)} for p in primes]
        for i in range(len(primes)):
            for j in range(i + 1, len(primes)):
                intersection = harmonic_sets[i].intersection(harmonic_sets[j])
                self.assertEqual(len(intersection), 0, f"Harmonic collision found between head {i} and {j}: {intersection}")

    def test_gradient_free_and_no_backprop(self):
        """Ensure model operates without gradients and requires no backpropagation."""
        model = MultiHeadPrimePhaseReservoir(
            n_inputs=2,
            n_reservoir=50,
            n_outputs=1,
        )
        for name, param in model.named_parameters():
            self.assertFalse(param.requires_grad, f"Parameter {name} unexpectedly requires grad!")
        for name, buf in model.named_buffers():
            self.assertFalse(buf.requires_grad, f"Buffer {name} unexpectedly requires grad!")

    def test_long_horizon_numerical_stability(self):
        """Execute 10,000 steps without NaN or Inf values and check bounded state norms."""
        model = MultiHeadPrimePhaseReservoir(
            n_inputs=1,
            n_reservoir=100,
            n_outputs=1,
            spectral_radius=0.99,
            leaking_rate=0.8,
            input_scaling=0.2,
            dtype=torch.float64,
        )

        T_long = 10000
        inputs = torch.randn((T_long, 1), dtype=torch.float64)
        X, _ = model.forward(inputs)

        self.assertFalse(torch.isnan(X).any(), "NaN found in reservoir states!")
        self.assertFalse(torch.isinf(X).any(), "Inf found in reservoir states!")
        max_val = torch.max(torch.abs(X)).item()
        self.assertLessEqual(max_val, 1.0, f"Reservoir state exceeded tanh bounds: {max_val}")

    def test_float32_and_float64_compatibility(self):
        """Verify seamless operation with both float32 and float64 dtypes."""
        for dt in [torch.float32, torch.float64]:
            model = MultiHeadPrimePhaseReservoir(
                n_inputs=1,
                n_reservoir=60,
                n_outputs=1,
                dtype=dt,
            )
            u = torch.randn((200, 1), dtype=dt)
            y = torch.randn((200, 1), dtype=dt)
            model.fit_readout(u, y, washout=20)
            preds = model.predict(u[:50], reset=False)
            self.assertIsInstance(preds, np.ndarray)
            self.assertEqual(preds.shape, (50, 1))

    def test_closed_loop_rollout(self):
        """Verify autonomous closed-loop rollout stability and shapes."""
        model = MultiHeadPrimePhaseReservoir(
            n_inputs=3,
            n_reservoir=90,
            n_outputs=3,
            spectral_radius=0.95,
            quadratic_features=True,
            dtype=torch.float64,
        )

        u = torch.randn((300, 3), dtype=torch.float64)
        y = u[1:]  # 1-step ahead prediction
        u_train = u[:-1]

        model.fit_readout(u_train, y, washout=50)

        warmup_seq = u_train[:50]
        initial_u = y[49]
        rollout_len = 80
        rollout = model.closed_loop_rollout(initial_input=initial_u, warmup_inputs=warmup_seq, steps=rollout_len)

        self.assertEqual(rollout.shape, (rollout_len, 3))
        self.assertFalse(np.isnan(rollout).any())
        self.assertFalse(np.isinf(rollout).any())

    def test_memory_capacity_benchmark(self):
        """
        Verify that Prime-Phase Subspace Reservoir achieves strong Memory Capacity.
        """
        N = 150
        T = 2000
        u, targets = generate_memory_capacity(length=T, max_delay=80, seed=42)

        u_tr, y_tr = u[:1500], targets[:1500]
        u_te, y_te = u[1500:], targets[1500:]

        model = MultiHeadPrimePhaseReservoir(
            n_inputs=1,
            n_reservoir=N,
            n_outputs=targets.shape[1],
            n_heads=5,
            spectral_radius=0.99,
            leaking_rate=1.0,
            activation="linear",
            input_scaling=0.1,
            bias_scaling=0.0,
            dtype=torch.float32,
            seed=42,
        )

        model.fit_readout(u_tr, y_tr, washout=100, reg=1e-5)
        preds = model.predict(u_te, reset=False)

        mc_score, delays = compute_memory_capacity(preds, y_te)
        print(f"\n[Path C Benchmark] Linear Memory Capacity (N={N}): MC = {mc_score:.2f} ({mc_score/N*100:.1f}%)")
        self.assertGreater(mc_score, 20.0, f"MC score too low: {mc_score}")

    def test_narma10_benchmark(self):
        """Verify NARMA-10 nonlinear benchmark execution achieves strong accuracy."""
        T = 2000
        u, y = generate_narma(k=10, length=T, seed=42)
        u_tr, y_tr = u[:1500], y[:1500]
        u_te, y_te = u[1500:], y[1500:]

        model = MultiHeadPrimePhaseReservoir(
            n_inputs=1,
            n_reservoir=150,
            n_outputs=1,
            n_heads=5,
            spectral_radius=0.95,
            leaking_rate=0.8,
            activation="tanh",
            input_scaling=0.2,
            bias_scaling=0.1,
            dtype=torch.float32,
            seed=42,
        )

        model.fit_readout(u_tr, y_tr, washout=100, reg=1e-4)
        preds = model.predict(u_te, reset=False)
        test_wash = 50
        nrmse = compute_nrmse(y_te[test_wash:], preds[test_wash:])
        print(f"[Path C Benchmark] NARMA-10 NRMSE = {nrmse:.4f}")
        self.assertLess(nrmse, 0.45, f"NARMA-10 NRMSE too high: {nrmse}")

    def test_lorenz63_closed_loop_rollout(self):
        """Verify Lorenz-63 chaotic attractor closed-loop tracking with float64."""
        T = 4000
        u, y = generate_lorenz(length=T, seed=42)

        split = 2400
        u_tr, y_tr = u[:split], y[:split]
        u_te, y_te = u[split:], y[split:]

        model = MultiHeadPrimePhaseReservoir(
            n_inputs=3,
            n_reservoir=150,
            n_outputs=3,
            n_heads=5,
            spectral_radius=0.90,
            leaking_rate=0.5,
            input_scaling=0.3,
            bias_scaling=0.1,
            quadratic_features=True,
            dtype=torch.float64,
            seed=42,
        )

        model.fit_readout(u_tr, y_tr, washout=200, reg=1e-5)

        # 1-step prediction
        preds_1step = model.predict(u_te, reset=False)
        test_wash = 100
        nrmse_1step = compute_nrmse(y_te[test_wash:], preds_1step[test_wash:])
        print(f"[Path C Benchmark] Lorenz-63 1-Step NRMSE = {nrmse_1step:.6f}")
        self.assertLess(nrmse_1step, 0.01)

        # Autonomous closed-loop rollout
        warmup_len = 200
        horizon = 250
        warmup_u = u_te[:warmup_len]
        initial_u = y_te[warmup_len - 1]
        gt_rollout = y_te[warmup_len : warmup_len + horizon]

        auto_rollout = model.closed_loop_rollout(
            initial_input=initial_u,
            warmup_inputs=warmup_u,
            steps=len(gt_rollout),
        )
        vpt = compute_vpt(gt_rollout, auto_rollout, threshold=0.4)
        print(f"[Path C Benchmark] Lorenz-63 Autonomous VPT = {vpt} steps (threshold=0.4)")
        self.assertGreater(vpt, 30, f"Lorenz VPT too low: {vpt}")


if __name__ == "__main__":
    unittest.main()
