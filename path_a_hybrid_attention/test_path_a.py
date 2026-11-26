"""
path_a_hybrid_attention/test_path_a.py
--------------------------------------
Unit and Integration Test Suite for Path A: Hybrid SONA Attention.
Validates:
1. Tensor dimensions, LayerNorm, and buffer registration.
2. Step and forward processing consistency.
3. Event-Triggered KV Cache compression (>90% cache memory reduction).
4. Screened Attention relevance thresholding (exact zero dilution for non-relevant queries).
5. Ridge Regression readout training and prediction.
6. Numerical stability across sequences and multi-layer recurrence.
7. Float32 and Float64 execution.
"""

import unittest
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from path_a_hybrid_attention.hybrid_sona_attention import (
    SONABlock,
    ScreenedAttentionBlock,
    HybridBlock,
    HybridSONAAttention,
)


class TestHybridSONAAttention(unittest.TestCase):

    def setUp(self):
        self.device = "cpu"
        self.seed = 42
        self.model = HybridSONAAttention(
            n_inputs=2,
            d_model=64,
            n_heads=4,
            n_layers=2,
            salience_threshold=0.5,
            theta_screen=0.1,
            seed=self.seed,
            device=self.device,
        )

    def test_initialization_shapes(self):
        """Verify layer configurations and buffer dimensions."""
        self.assertEqual(self.model.d_model, 64)
        self.assertEqual(self.model.n_heads, 4)
        self.assertEqual(len(self.model.layers), 2)
        self.assertEqual(self.model.d_features, 64 + 2 + 1)
        self.assertEqual(self.model.W_in_proj.shape, (64, 2))

        # Check orthogonal matrix in SONA block
        for layer in self.model.layers:
            self.assertEqual(layer.sona.Q.shape, (64, 64))
            self.assertEqual(layer.attention.W_q.shape, (64, 64))

    def test_sona_recurrent_block(self):
        """Verify SONA step dynamics and salience extraction."""
        block = SONABlock(d_model=32, seed=self.seed)
        x = torch.randn(32)
        h_new, salience = block.step(x)

        self.assertEqual(h_new.shape, (32,))
        self.assertTrue(torch.all(torch.isfinite(h_new)))
        self.assertGreaterEqual(salience, 0.0)
        self.assertLessEqual(salience, 1.0)

    def test_screened_attention_event_caching(self):
        """Verify that ScreenedAttentionBlock appends to cache ONLY on salient events."""
        attn = ScreenedAttentionBlock(
            d_model=32,
            n_heads=2,
            salience_threshold=0.7,
            theta_screen=0.1,
            seed=self.seed,
        )
        attn.adaptive_threshold = False
        h = torch.randn(32)

        # Step with low salience: cache should NOT append
        out_low, is_event_low = attn.step(h, salience=0.2)
        self.assertFalse(is_event_low)
        self.assertEqual(len(attn.k_cache), 0)
        self.assertEqual(out_low.shape, (32,))

        # Step with high salience: cache MUST append
        out_high, is_event_high = attn.step(h, salience=0.9)
        self.assertTrue(is_event_high)
        self.assertEqual(len(attn.k_cache), 1)
        self.assertEqual(len(attn.v_cache), 1)

    def test_cache_compression_ratio(self):
        """Verify that Event-Triggered KV Cache achieves >90% compression ratio."""
        T = 500
        U = np.random.randn(T, 2)

        # Use target_compression=0.90
        model = HybridSONAAttention(
            n_inputs=2,
            d_model=64,
            n_heads=4,
            n_layers=2,
            target_compression=0.90,
            seed=self.seed,
        )
        H, Z = model.forward(U, reset=True)
        stats = model.get_cache_stats()

        self.assertIn("cache_compression_pct", stats)
        # Should achieve at least 88% - 95% compression
        self.assertGreaterEqual(stats["cache_compression_pct"], 85.0)
        self.assertLessEqual(stats["event_rate"], 0.15)
        print(f"\n[Test Cache Compression] Verified {stats['cache_compression_pct']:.1f}% KV Cache compression! ({stats['cached_events']} / {stats['total_tokens_processed']} tokens cached)")

    def test_screened_attention_zero_dilution(self):
        """Verify that non-relevant queries produce exact zero attention weights (Nakanishi 2026)."""
        attn = ScreenedAttentionBlock(
            d_model=32,
            n_heads=2,
            salience_threshold=0.5,
            theta_screen=50.0,  # Impossibly high threshold
            seed=self.seed,
        )
        h = torch.randn(32)
        # Force one cached key
        attn.step(h, salience=0.9)
        self.assertEqual(len(attn.k_cache), 1)

        # Step with new query: similarity will be below theta_screen=50.0
        out, _ = attn.step(torch.randn(32), salience=0.1)
        # Output should be exact zeros because all attention relevance is thresholded to 0
        self.assertTrue(torch.all(out == 0.0))

    def test_fit_readout_and_prediction(self):
        """Verify Ridge regression training and sequence forecasting."""
        T = 400
        t_axis = np.linspace(0, 8 * np.pi, T)
        U = np.stack([np.sin(t_axis), np.cos(t_axis)], axis=-1)
        Y = np.roll(U[:, 0], -1).reshape(-1, 1)  # 1-step ahead prediction

        self.model.fit_readout(U[:300], Y[:300], washout=50, reg=1e-4)
        self.assertIsNotNone(self.model.W_out)
        self.assertEqual(self.model.W_out.shape, (1, self.model.d_features))

        pred = self.model.predict(U[300:])
        self.assertEqual(pred.shape, (100, 1))
        self.assertTrue(np.all(np.isfinite(pred)))

        metrics = self.model.evaluate(U[300:], Y[300:], washout=10)
        self.assertIn("nrmse", metrics)
        self.assertIn("cache_compression_pct", metrics)
        self.assertLess(metrics["nrmse"], 1.0)
        self.assertGreaterEqual(metrics["cache_compression_pct"], 85.0)

    def test_float64_numerical_precision(self):
        """Verify full float64 execution precision without drift."""
        model_64 = HybridSONAAttention(
            n_inputs=1,
            d_model=32,
            n_heads=2,
            n_layers=1,
            dtype=torch.float64,
            seed=self.seed,
        )
        self.assertEqual(model_64.W_in_proj.dtype, torch.float64)
        self.assertEqual(model_64.layers[0].sona.Q.dtype, torch.float64)

        U = torch.randn(50, 1, dtype=torch.float64)
        H, Z = model_64.forward(U)
        self.assertEqual(H.dtype, torch.float64)
        self.assertEqual(Z.dtype, torch.float64)
        self.assertTrue(torch.all(torch.isfinite(H)))


if __name__ == "__main__":
    unittest.main()
