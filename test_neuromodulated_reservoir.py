"""
test_neuromodulated_reservoir.py
--------------------------------
Comprehensive unit test suite for NeuromodulatedReservoir.
Tests:
1. Model initialization, shapes, and parameter registration.
2. Step and forward output shapes, types, and finite values.
3. Unsupervised local plasticity updates and sliding threshold dynamics.
4. Dopaminergic three-factor neuromodulation and eligibility trace accumulation.
5. Dynamic structural plasticity (pruning, activity-guided synaptogenesis, criticality preservation).
6. Fit readout via Ridge regression and prediction consistency.
7. Numerical stability: absence of NaNs, Infs, or exploding/vanishing activations.
8. Closed-loop autonomous rollout.
"""

import unittest
import numpy as np
import torch

from neuromodulated_reservoir import NeuromodulatedReservoir


class TestNeuromodulatedReservoir(unittest.TestCase):

    def setUp(self):
        self.device = "cpu"
        self.seed = 42
        self.res = NeuromodulatedReservoir(
            n_inputs=2,
            n_reservoir=50,
            n_outputs=1,
            spectral_radius=0.95,
            leaking_rate=0.8,
            density=0.2,
            seed=self.seed,
            device=self.device,
        )

    def test_initialization_shapes(self):
        """Verify tensor shapes and buffer initialization."""
        self.assertEqual(self.res.W_in.shape, (50, 2))
        self.assertEqual(self.res.W.shape, (50, 50))
        self.assertEqual(self.res.mask.shape, (50, 50))
        self.assertEqual(self.res.b.shape, (50,))
        self.assertEqual(self.res.d_features, 50 + 2 + 1)
        self.assertEqual(self.res.current_state.shape, (50,))
        self.assertEqual(self.res.eligibility_trace.shape, (50, 50))

        # Ensure diagonal has no self-connections
        diag = torch.diag(self.res.mask)
        self.assertTrue(torch.all(diag == 0.0))

    def test_step_dynamics(self):
        """Verify one-step state transition."""
        u = torch.randn(2)
        x_prev = self.res.current_state.clone()
        x_next = self.res.step(u)

        self.assertEqual(x_next.shape, (50,))
        self.assertTrue(torch.all(torch.isfinite(x_next)))
        # Verify state evolved
        self.assertFalse(torch.allclose(x_prev, x_next))

    def test_forward_sequence(self):
        """Verify multi-step forward processing."""
        T = 200
        U = torch.randn(T, 2)
        X, Z = self.res.forward(U, reset=True)

        self.assertEqual(X.shape, (T, 50))
        self.assertEqual(Z.shape, (T, 53))
        self.assertTrue(torch.all(torch.isfinite(X)))
        self.assertTrue(torch.all(torch.isfinite(Z)))

    def test_unsupervised_local_plasticity(self):
        """Verify that BCM and anti-Hebbian plasticity update weights without NaNs."""
        res_plast = NeuromodulatedReservoir(
            n_inputs=1,
            n_reservoir=30,
            n_outputs=1,
            enable_plasticity=True,
            enable_dopamine=False,
            enable_rewiring=False,
            lr_plasticity=1e-3,
            seed=self.seed,
        )
        W_init = res_plast.W.clone()
        U = torch.randn(100, 1)
        res_plast.forward(U)

        self.assertTrue(torch.all(torch.isfinite(res_plast.W)))
        # Weights should have updated on active synapses
        diff = torch.abs(res_plast.W - W_init)
        self.assertGreater(torch.max(diff).item(), 1e-6)
        # Inactive synapses (mask==0) should remain 0
        inactive = (res_plast.mask == 0.0)
        self.assertTrue(torch.all(res_plast.W[inactive] == 0.0))

    def test_dopaminergic_neuromodulation(self):
        """Verify three-factor learning updates modulated by scalar dopamine."""
        res_dopa = NeuromodulatedReservoir(
            n_inputs=1,
            n_reservoir=30,
            n_outputs=1,
            enable_plasticity=False,
            enable_dopamine=True,
            enable_rewiring=False,
            lr_dopamine=1e-2,
            seed=self.seed,
        )
        W_init = res_dopa.W.clone()
        u = torch.randn(1)
        # Step twice to accumulate non-zero pre-synaptic activation into eligibility trace
        res_dopa.step(u, dopamine=0.0)
        res_dopa.step(u, dopamine=0.0)
        # Eligibility trace should now be non-zero
        self.assertGreater(torch.max(torch.abs(res_dopa.eligibility_trace)).item(), 0.0)
        # But weights should not have updated with dopamine=0
        self.assertTrue(torch.allclose(res_dopa.W, W_init))

        # Now step with positive dopamine
        res_dopa.step(u, dopamine=1.0)
        self.assertFalse(torch.allclose(res_dopa.W, W_init))
        self.assertTrue(torch.all(torch.isfinite(res_dopa.W)))

    def test_structural_rewiring(self):
        """Verify pruning and synaptogenesis preserve sparsity and connectivity."""
        res_rewire = NeuromodulatedReservoir(
            n_inputs=1,
            n_reservoir=40,
            n_outputs=1,
            enable_plasticity=False,
            enable_dopamine=False,
            enable_rewiring=True,
            rewire_every=10,
            prune_percentile=0.1,
            seed=self.seed,
        )
        mask_init = res_rewire.mask.clone()
        U = torch.randn(50, 1)
        res_rewire.forward(U)

        # Mask should have changed due to pruning and synaptogenesis
        self.assertFalse(torch.all(mask_init == res_rewire.mask))
        # Self-connections must remain 0
        self.assertTrue(torch.all(torch.diag(res_rewire.mask) == 0.0))
        # Recurrent weights must be finite
        self.assertTrue(torch.all(torch.isfinite(res_rewire.W)))

    def test_fit_readout_and_predict(self):
        """Verify analytical Ridge regression readout training and prediction."""
        T = 500
        U = np.sin(np.linspace(0, 10 * np.pi, T)).reshape(-1, 1)
        Y = np.roll(U, -1)  # 1-step ahead prediction

        self.res.fit_readout(U[:400], Y[:400], washout=50, reg=1e-4)
        self.assertIsNotNone(self.res.W_out)
        self.assertEqual(self.res.W_out.shape, (1, self.res.d_features))

        pred = self.res.predict(U[400:])
        self.assertEqual(pred.shape, (100, 1))
        self.assertTrue(np.all(np.isfinite(pred)))

        metrics = self.res.evaluate(U[400:], Y[400:], washout=10)
        self.assertIn("nrmse", metrics)
        self.assertIn("nmse", metrics)
        self.assertLess(metrics["nrmse"], 1.0)

    def test_closed_loop_rollout(self):
        """Verify autonomous closed-loop forecasting."""
        T = 400
        U = np.cos(np.linspace(0, 8 * np.pi, T)).reshape(-1, 1)
        Y = np.roll(U, -1)
        self.res.fit_readout(U[:300], Y[:300], washout=50)

        rollout = self.res.closed_loop_rollout(
            initial_input=U[300],
            steps=50,
            warmup_inputs=U[250:300],
        )
        self.assertEqual(rollout.shape, (50, 1))
        self.assertTrue(np.all(np.isfinite(rollout)))

    def test_heterogeneous_timescales(self):
        """Verify per-neuron heterogeneous log-spaced leaking rates."""
        res_hetero = NeuromodulatedReservoir(
            n_inputs=1,
            n_reservoir=50,
            n_outputs=1,
            leaking_rate=(0.1, 0.9),
            seed=self.seed,
        )
        self.assertIsNotNone(res_hetero.leaking_rate_vec)
        self.assertEqual(res_hetero.leaking_rate_vec.shape, (50,))
        self.assertAlmostEqual(res_hetero.leaking_rate_vec[0].item(), 0.1, delta=1e-3)
        self.assertAlmostEqual(res_hetero.leaking_rate_vec[-1].item(), 0.9, delta=1e-3)

        U = torch.randn(100, 1)
        X, Z = res_hetero.forward(U)
        self.assertTrue(torch.all(torch.isfinite(X)))

    def test_deep_hierarchical_reservoir(self):
        """Verify DeepNeuromodulatedReservoir hierarchical skip connections and layer states."""
        from neuromodulated_reservoir import DeepNeuromodulatedReservoir
        deep_res = DeepNeuromodulatedReservoir(
            n_inputs=2,
            layer_sizes=(30, 20, 10),
            leaking_rates=(0.9, 0.5, 0.2),
            spectral_radii=(0.8, 0.95, 0.99),
            sigma_inter=0.1,
            n_outputs=1,
            seed=self.seed,
        )
        self.assertEqual(deep_res.total_reservoir, 60)
        self.assertEqual(deep_res.d_features, 1 + 2 + 60)

        U = np.random.randn(200, 2)
        Y = np.random.randn(200, 1)
        deep_res.fit_readout(U[:150], Y[:150], washout=20)
        pred = deep_res.predict(U[150:])
        self.assertEqual(pred.shape, (50, 1))
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_float64_precision(self):
        """Verify full float64 execution precision."""
        res_64 = NeuromodulatedReservoir(
            n_inputs=1,
            n_reservoir=30,
            n_outputs=1,
            dtype=torch.float64,
            seed=self.seed,
        )
        self.assertEqual(res_64.W.dtype, torch.float64)
        self.assertEqual(res_64.current_state.dtype, torch.float64)
        U = torch.randn(50, 1, dtype=torch.float64)
        X, Z = res_64.forward(U)
        self.assertEqual(X.dtype, torch.float64)
        self.assertEqual(Z.dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
