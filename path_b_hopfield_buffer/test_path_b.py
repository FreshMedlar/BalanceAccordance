#!/usr/bin/env python3
"""
test_path_b.py
--------------
Comprehensive verification test suite for Path B:
SONA Reservoir + External Continuous Hopfield / Associative Memory Bank.
"""

import os
import sys
import unittest
import math
import numpy as np
import torch

# Ensure parent directory is in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from sona_hopfield_memory import ContinuousHopfieldBank, SONAHopfieldReservoir
from benchmarks import (
    generate_memory_capacity,
    generate_narma,
    generate_mackey_glass,
    compute_nrmse,
    compute_memory_capacity,
    compute_vpt,
)


class TestContinuousHopfieldBank(unittest.TestCase):
    """Unit tests for ContinuousHopfieldBank."""

    def setUp(self):
        self.capacity = 16
        self.d_key = 32
        self.d_val = 2
        self.bank = ContinuousHopfieldBank(
            capacity=self.capacity,
            d_key=self.d_key,
            d_val=self.d_val,
            salience_threshold=0.5,
            similarity_threshold=0.3,
            match_threshold=0.8,
            lr_hebbian=0.2,
            dtype=torch.float64,
        )

    def test_empty_retrieval(self):
        """Empty memory bank must return exact zeros."""
        query = torch.randn(self.d_key, dtype=torch.float64)
        val, attn = self.bank.retrieve(query)
        self.assertEqual(val.shape, (self.d_val,))
        self.assertTrue(torch.all(val == 0.0))
        self.assertTrue(torch.all(attn == 0.0))

    def test_salience_filtering(self):
        """Low-salience events must be discarded (zero write)."""
        key = torch.randn(self.d_key, dtype=torch.float64)
        val = torch.tensor([1.0, 2.0], dtype=torch.float64)

        # Below threshold: filtered
        written = self.bank.write_event(key, val, salience=0.3)
        self.assertFalse(written)
        self.assertEqual(self.bank.current_size, 0)
        self.assertEqual(self.bank.total_write_events, 0)

        # Above threshold: accepted
        written = self.bank.write_event(key, val, salience=0.7)
        self.assertTrue(written)
        self.assertEqual(self.bank.current_size, 1)
        self.assertEqual(self.bank.total_write_events, 1)

    def test_screened_associative_retrieval(self):
        """Retrieved memory must match stored value when query is close, and zero when orthogonal."""
        key = torch.zeros(self.d_key, dtype=torch.float64)
        key[0] = 1.0  # Unit vector along dimension 0
        val = torch.tensor([4.2, -7.5], dtype=torch.float64)

        self.bank.write_event(key, val, salience=0.9)

        # 1. Matching query
        query_match = key.clone()
        ret_val, attn = self.bank.retrieve(query_match)
        self.assertTrue(torch.allclose(ret_val, val, atol=1e-5))
        self.assertGreater(attn[0].item(), 0.9)

        # 2. Orthogonal / Irrelevant query (must be screened out completely)
        query_ortho = torch.zeros(self.d_key, dtype=torch.float64)
        query_ortho[1] = 1.0  # Cosine similarity is 0.0, below threshold 0.3
        ret_val_ortho, attn_ortho = self.bank.retrieve(query_ortho)
        self.assertTrue(torch.all(ret_val_ortho == 0.0))
        self.assertTrue(torch.all(attn_ortho == 0.0))

    def test_online_hebbian_delta_update(self):
        """Similar key must refine existing slot via Hebbian delta rather than allocating new slot."""
        key1 = torch.zeros(self.d_key, dtype=torch.float64)
        key1[0] = 1.0
        val1 = torch.tensor([10.0, 20.0], dtype=torch.float64)
        self.bank.write_event(key1, val1, salience=0.8)
        self.assertEqual(self.bank.current_size, 1)
        self.assertEqual(self.bank.hebbian_update_count, 0)

        # Perturbed key (similarity ~0.99 > 0.8 match_threshold)
        key2 = key1.clone()
        key2[1] = 0.05
        val2 = torch.tensor([12.0, 22.0], dtype=torch.float64)

        written = self.bank.write_event(key2, val2, salience=0.8)
        self.assertTrue(written)
        # Slot count must remain 1 (no duplicate slot)
        self.assertEqual(self.bank.current_size, 1)
        self.assertEqual(self.bank.hebbian_update_count, 1)

        # Value must have moved towards val2 via Hebbian delta
        expected_val = val1 + 0.2 * (val2 - val1)
        self.assertTrue(torch.allclose(self.bank.values[0], expected_val, atol=1e-5))

    def test_lru_capacity_eviction(self):
        """Memory bank must evict least-recently-used slot when capacity is reached."""
        for i in range(self.capacity):
            k = torch.zeros(self.d_key, dtype=torch.float64)
            k[i % self.d_key] = 1.0
            v = torch.tensor([float(i), float(-i)], dtype=torch.float64)
            self.bank.write_event(k, v, salience=0.9)

        self.assertEqual(self.bank.current_size, self.capacity)

        # Next novel write must overwrite an existing slot without raising error
        novel_k = torch.randn(self.d_key, dtype=torch.float64)
        novel_v = torch.tensor([999.0, 999.0], dtype=torch.float64)
        written = self.bank.write_event(novel_k, novel_v, salience=0.9)
        self.assertTrue(written)
        self.assertEqual(self.bank.current_size, self.capacity)


class TestSONAHopfieldReservoir(unittest.TestCase):
    """Unit tests for full SONAHopfieldReservoir architecture."""

    def setUp(self):
        self.n_inputs = 1
        self.n_reservoir = 64
        self.n_outputs = 1
        self.model = SONAHopfieldReservoir(
            n_inputs=self.n_inputs,
            n_reservoir=self.n_reservoir,
            n_outputs=self.n_outputs,
            spectral_radius=0.99,
            memory_capacity=32,
            salience_threshold=0.45,
            dtype=torch.float64,
            seed=42,
        )

    def test_initialization_and_unitary_spectrum(self):
        """Orthogonal matrix Q must preserve singular values ~= spectral_radius."""
        s = torch.linalg.svdvals(self.model.Q)
        max_s = torch.max(s).item()
        min_s = torch.min(s).item()
        self.assertAlmostEqual(max_s, 0.99, places=3)
        self.assertAlmostEqual(min_s, 0.99, places=3)

    def test_single_step(self):
        """Step must return state, retrieved memory context, and salience score."""
        u_t = torch.tensor([0.5], dtype=torch.float64)
        x_new, m_t, salience = self.model.step(u_t)

        self.assertEqual(x_new.shape, (self.n_reservoir,))
        self.assertEqual(m_t.shape, (self.n_inputs,))
        self.assertTrue(0.0 <= salience <= 1.0)
        self.assertTrue(torch.all(torch.abs(x_new) <= 1.0))

    def test_forward_trajectory(self):
        """Forward pass over sequence must yield consistent state and feature dimensions."""
        T = 50
        U = torch.randn(T, self.n_inputs, dtype=torch.float64) * 0.5
        X, Z = self.model.forward(U, reset=True)

        self.assertEqual(X.shape, (T, self.n_reservoir))
        self.assertEqual(Z.shape, (T, self.model.d_features))
        self.assertFalse(torch.isnan(X).any())
        self.assertFalse(torch.isnan(Z).any())

    def test_fit_readout_and_predict(self):
        """Fit readout via closed-form Ridge Regression and predict output."""
        T = 300
        U = torch.randn(T, self.n_inputs, dtype=torch.float64) * 0.5
        Y = torch.sin(U * 2.0)

        self.model.fit_readout(U, Y, washout=50, reg=1e-4)
        self.assertIsNotNone(self.model.W_out)
        self.assertEqual(self.model.W_out.shape, (self.n_outputs, self.model.d_features))

        # Predict
        Y_pred = self.model.predict(U, reset=False)
        self.assertEqual(Y_pred.shape, (T, self.n_outputs))
        self.assertFalse(torch.isnan(Y_pred).any())

        metrics = self.model.evaluate(U, Y, washout=50)
        self.assertIn("nrmse", metrics)
        self.assertLess(metrics["nrmse"], 1.0)

    def test_closed_loop_rollout(self):
        """Autonomous closed-loop rollout must generate valid finite trajectory."""
        T = 200
        U = torch.randn(T, self.n_inputs, dtype=torch.float64) * 0.2
        Y = U.clone()  # 1-step task

        self.model.fit_readout(U, Y, washout=30, reg=1e-4)
        rollout = self.model.closed_loop_rollout(initial_input=np.array([0.1]), steps=50)

        self.assertEqual(rollout.shape, (50, self.n_outputs))
        self.assertTrue(np.all(np.isfinite(rollout)))

    def test_cache_compression(self):
        """Event-driven salience gating must achieve significant cache compression."""
        T = 500
        # Input with sparse pulses (salient only occasionally)
        U = np.zeros((T, 1), dtype=np.float64)
        U[np.random.rand(T) < 0.1] = 1.0

        self.model.forward(U, reset=True)
        stats = self.model.hopfield_bank.get_stats()

        self.assertGreater(stats["cache_compression_ratio"], 0.70)
        self.assertLess(stats["total_write_events"], T * 0.30)

    def test_numerical_stability_long_run(self):
        """5,000 steps without NaN/Inf, keeping states bounded."""
        T = 5000
        U = np.random.uniform(-0.5, 0.5, size=(T, self.n_inputs))
        X, Z = self.model.forward(U, reset=True)

        self.assertFalse(torch.isnan(X).any())
        self.assertFalse(torch.isinf(X).any())
        self.assertLessEqual(torch.max(torch.abs(X)).item(), 1.5)


class TestPathBBenchmarks(unittest.TestCase):
    """End-to-end benchmark verification for Path B."""

    def test_memory_capacity_benchmark(self):
        """Test Memory Capacity performance."""
        data_len = 2500
        max_delay = 40
        u, Y = generate_memory_capacity(length=data_len, max_delay=max_delay, seed=42)

        split = int(0.7 * data_len)
        u_tr, Y_tr = u[:split], Y[:split]
        u_te, Y_te = u[split:], Y[split:]

        model = SONAHopfieldReservoir(
            n_inputs=1,
            n_reservoir=100,
            n_outputs=max_delay,
            spectral_radius=0.99,
            leaking_rate=1.0,
            input_scaling=0.1,
            bias_scaling=0.0,
            enable_screening=False,
            memory_capacity=64,
            salience_threshold=0.40,
            dynamic_gain_control=False,
            dtype=torch.float64,
            seed=42,
        )

        model.fit_readout(u_tr, Y_tr, washout=100, reg=1e-4)
        Y_pred = model.predict(u_te, reset=False)

        test_wash = 50
        mc_score, mc_profile = compute_memory_capacity(
            Y_te[test_wash:].detach().cpu().numpy() if isinstance(Y_te, torch.Tensor) else Y_te[test_wash:],
            Y_pred[test_wash:].detach().cpu().numpy() if isinstance(Y_pred, torch.Tensor) else Y_pred[test_wash:],
        )

        # Must achieve strong memory capacity (> 30 for N=100 with max_delay=40)
        self.assertGreater(mc_score, 30.0)

    def test_narma10_benchmark(self):
        """Test NARMA-10 benchmark performance."""
        data_len = 2000
        u, y = generate_narma(k=10, length=data_len, seed=42)

        split = int(0.7 * data_len)
        u_tr, y_tr = u[:split], y[:split]
        u_te, y_te = u[split:], y[split:]

        model = SONAHopfieldReservoir(
            n_inputs=1,
            n_reservoir=120,
            n_outputs=1,
            spectral_radius=0.95,
            memory_capacity=64,
            salience_threshold=0.40,
            dynamic_gain_control=True,
            dtype=torch.float64,
            seed=42,
        )

        model.fit_readout(u_tr, y_tr, washout=100, reg=1e-4)
        y_pred = model.predict(u_te, reset=False)

        test_wash = 50
        nrmse = compute_nrmse(y_te[test_wash:], y_pred[test_wash:])
        self.assertLess(nrmse, 0.60)

    def test_lorenz63_chaotic_tracking_and_rollout(self):
        """Test Lorenz-63 3D chaotic attractor tracking and autonomous rollout."""
        from benchmarks import generate_lorenz, compute_attractor_divergence

        data_len = 2500
        u_lor, y_lor = generate_lorenz(length=data_len, dt=0.01, seed=42)
        split = int(0.7 * data_len)
        u_tr, y_tr = u_lor[:split], y_lor[:split]
        u_te, y_te = u_lor[split:], y_lor[split:]

        model = SONAHopfieldReservoir(
            n_inputs=3,
            n_reservoir=150,
            n_outputs=3,
            spectral_radius=0.95,
            leaking_rate=0.8,
            memory_capacity=64,
            salience_threshold=0.40,
            dynamic_gain_control=True,
            normalize_inputs=True,
            dtype=torch.float64,
            seed=42,
        )

        model.fit_readout(u_tr, y_tr, washout=100, reg=1e-6)
        pred = model.predict(u_te, reset=False)

        test_wash = 50
        nrmse = compute_nrmse(y_te[test_wash:], pred[test_wash:])
        self.assertLess(nrmse, 0.05)

        # Autonomous closed loop rollout
        warmup_len = 200
        rollout_pred = model.closed_loop_rollout(
            initial_input=y_te[warmup_len - 1],
            steps=150,
            warmup_inputs=u_te[:warmup_len],
        )
        gt = y_te[warmup_len : warmup_len + 150]
        vpt = compute_vpt(gt, rollout_pred, threshold=0.4)
        diag = compute_attractor_divergence(gt, rollout_pred)

        self.assertGreaterEqual(vpt, 20)
        self.assertTrue(diag["is_stable"])


if __name__ == "__main__":
    unittest.main()
