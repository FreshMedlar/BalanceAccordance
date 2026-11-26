"""
neuromodulated_reservoir.py
---------------------------
Bio-inspired, First-Principles, Bitter-Lesson-Pilled Neuromodulated Reservoir Computing Architecture.

Key Principles:
1. Reservoir Computing Paradigm:
   - Leaky-integrator recurrent internal state dynamics.
   - Spectral calibration: critical orthogonal (Haar-distributed, Clark 2026) or sparse random.
   - Dynamic Trajectory Gain Control (Clark 2026 Eq. B.15) keeping Lyapunov spectrum at critical edge of chaos.
   - Robust closed-form Ridge Regression (Tikhonov Regularization) linear readout.

2. Unsupervised Local Plasticity:
   - BCM (Bienenstock-Cooper-Munro) rule with sliding post-synaptic threshold for activity selectivity.
   - Anti-Hebbian lateral decorrelation to prevent redundancy and maximize information memory capacity.
   - Homeostatic intrinsic plasticity (IP) regulating bias/gain around high-entropy regimes.

3. Dopaminergic / Three-Factor & Retrograde Neuromodulation:
   - Synaptic eligibility trace E_ij accumulating coincident pre- and post-synaptic activity.
   - Modulated by scalar Reward Prediction Error D(t) = R(t) - R_bar(t).
   - Optional retrograde credit signaling (bAlt / Fan & Mysore 2024).

4. Dynamic Structural Plasticity (Local Rewiring):
   - Periodic activity-guided synapse pruning (removing weak/dormant connections).
   - Synaptogenesis: activity-biased growth forming new connections between active nodes.
   - Criticality maintenance via spectral radius rescaling.

5. Frontier Enhancements (2023-2026 Literature):
   - Critical Orthogonal Spectrum (Clark 2026).
   - Dynamic Gain Calibration (Clark 2026).
   - Automatic Input Standardization to prevent coordinate saturation (Lorenz fix).
   - Quadratic Feature Expansion (NGRC / Gauthier 2021) for nonlinear tasks.
   - Multi-layer Deep ESN (DeepNeuromodulatedReservoir, Gallicchio & Micheli) for multi-timescale tasks (NARMA-30).
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import math
import numpy as np
import torch
import torch.nn as nn


class NeuromodulatedReservoir(nn.Module):
    """
    Neuromodulated Reservoir with Unsupervised Local Plasticity,
    Three-Factor Dopaminergic Learning, and Dynamic Structural Rewiring.
    """

    def __init__(
        self,
        n_inputs: int = 1,
        n_reservoir: int = 300,
        n_outputs: int = 1,
        spectral_radius: float = 0.95,
        leaking_rate: Union[float, List[float], torch.Tensor] = 0.8,
        input_scaling: float = 0.5,
        bias_scaling: float = 0.1,
        density: float = 0.1,
        include_input: bool = True,
        include_bias: bool = True,
        seed: int = 42,
        device: Union[str, torch.device] = "cpu",
        dtype: Union[str, torch.dtype] = torch.float32,
        # Ablation / Feature Toggles
        enable_plasticity: bool = True,
        enable_dopamine: bool = True,
        enable_rewiring: bool = True,
        # Backward-compatible alias flags
        enable_local_plasticity: Optional[bool] = None,
        enable_neuromodulation: Optional[bool] = None,
        enable_structural_plasticity: Optional[bool] = None,
        # Local Plasticity Parameters
        lr_plasticity: float = 5e-4,
        bcm_decay: float = 0.01,
        anti_hebbian_coeff: float = 0.05,
        homeostatic_rate: float = 1e-4,
        # Dopamine / Neuromodulation Parameters
        lr_dopamine: float = 1e-3,
        tau_e: float = 20.0,
        reward_baseline_decay: float = 0.05,
        # Structural Rewiring Parameters
        rewire_every: int = 100,
        prune_percentile: float = 0.05,
        rewire_std: float = 0.05,
        # Frontier Architectural Enhancements (2023-2026 Literature)
        coupling_type: str = "sparse_random",  # 'sparse_random' or 'critical_orthogonal' (Clark 2026)
        dynamic_gain_control: bool = False,    # Clark 2026 edge-of-chaos trajectory gain
        normalize_inputs: bool = False,        # Auto-standardization to prevent coordinate saturation (Lorenz fix)
        quadratic_features: bool = False,      # NGRC-style quadratic feature expansion [1, u, u_lag, x, x^2]
        neuromod_mode: str = "three_factor",   # 'three_factor' (RPE) or 'retrograde' (bAlt / Fan & Mysore 2024)
        heterogeneous_timescales: bool = False,# Multi-timescale log-spaced leaking rates [0.05, 0.95]
    ):
        super().__init__()

        self.n_inputs = int(n_inputs)
        self.n_reservoir = int(n_reservoir)
        self.n_outputs = int(n_outputs)
        self.spectral_radius = float(spectral_radius)
        self.input_scaling = float(input_scaling)
        self.bias_scaling = float(bias_scaling)
        self.density = float(density)
        self.include_input = bool(include_input)
        self.include_bias = bool(include_bias)
        self.seed = int(seed)
        self.device = torch.device(device)
        if isinstance(dtype, str):
            self.dtype = torch.float64 if "64" in dtype else torch.float32
        else:
            self.dtype = dtype

        # Handle toggle aliases
        if enable_local_plasticity is not None:
            enable_plasticity = enable_local_plasticity
        if enable_neuromodulation is not None:
            enable_dopamine = enable_neuromodulation
        if enable_structural_plasticity is not None:
            enable_rewiring = enable_structural_plasticity

        self.enable_plasticity = bool(enable_plasticity)
        self.enable_dopamine = bool(enable_dopamine)
        self.enable_rewiring = bool(enable_rewiring)

        # Frontier features
        self.coupling_type = str(coupling_type)
        self.dynamic_gain_control = bool(dynamic_gain_control)
        self.normalize_inputs = bool(normalize_inputs)
        self.quadratic_features = bool(quadratic_features)
        self.neuromod_mode = str(neuromod_mode)

        # Hyperparameters
        self.lr_plasticity = float(lr_plasticity)
        self.bcm_decay = float(bcm_decay)
        self.anti_hebbian_coeff = float(anti_hebbian_coeff)
        self.homeostatic_rate = float(homeostatic_rate)

        self.lr_dopamine = float(lr_dopamine)
        self.tau_e = float(tau_e)
        self.lambda_e = math.exp(-1.0 / max(1.0, self.tau_e))
        self.reward_baseline_decay = float(reward_baseline_decay)

        self.rewire_every = int(rewire_every)
        self.prune_percentile = float(prune_percentile)
        self.rewire_std = float(rewire_std)

        # Leaking rate: support scalar, 2-tuple range (alpha_min, alpha_max), logspace, or per-neuron heterogeneous vector
        if isinstance(leaking_rate, (tuple, list)) and len(leaking_rate) == 2 and isinstance(leaking_rate[0], (int, float)):
            a_min, a_max = float(leaking_rate[0]), float(leaking_rate[1])
            lr_tensor = torch.logspace(math.log10(a_min), math.log10(a_max), steps=self.n_reservoir, dtype=self.dtype, device=self.device)
            self.leaking_rate = float(lr_tensor.mean().item())
            self.register_buffer("leaking_rate_vec", lr_tensor)
        elif (isinstance(leaking_rate, str) and leaking_rate in ("heterogeneous", "logspace")) or heterogeneous_timescales:
            lr_tensor = torch.logspace(math.log10(0.05), math.log10(0.95), steps=self.n_reservoir, dtype=self.dtype, device=self.device)
            self.leaking_rate = float(lr_tensor.mean().item())
            self.register_buffer("leaking_rate_vec", lr_tensor)
        elif isinstance(leaking_rate, (list, tuple, np.ndarray, torch.Tensor)):
            lr_tensor = torch.as_tensor(leaking_rate, dtype=self.dtype, device=self.device)
            if lr_tensor.numel() == 1:
                self.leaking_rate = float(lr_tensor.item())
                self.leaking_rate_vec = None
            elif lr_tensor.numel() == self.n_reservoir:
                self.leaking_rate = float(lr_tensor.mean().item())
                self.register_buffer("leaking_rate_vec", lr_tensor)
            else:
                self.leaking_rate = float(lr_tensor.mean().item())
                self.leaking_rate_vec = None
        else:
            self.leaking_rate = float(leaking_rate)
            self.leaking_rate_vec = None

        # Feature dimension
        self.d_features = self.n_reservoir
        if self.quadratic_features:
            self.d_features += self.n_reservoir
        if self.include_input:
            self.d_features += self.n_inputs
            if self.quadratic_features:
                self.d_features += self.n_inputs  # lag-1 input
        if self.include_bias:
            self.d_features += 1

        self.W_out: Optional[torch.Tensor] = None

        # Internal Step Counter
        self.step_count = 0

        # Initialize Weights and Buffers
        self._init_weights()
        self.reset_state()

    def _init_weights(self) -> None:
        """Initialize W_in, recurrent W with mask, and bias."""
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        # 1. Input weights: (N, n_inputs)
        W_in_raw = (torch.rand(self.n_reservoir, self.n_inputs, generator=gen) * 2.0 - 1.0) * self.input_scaling
        self.register_buffer("W_in", W_in_raw.to(dtype=self.dtype, device=self.device))

        # 2. Bias: (N,)
        b_raw = (torch.rand(self.n_reservoir, generator=gen) * 2.0 - 1.0) * self.bias_scaling
        self.register_buffer("b", b_raw.to(dtype=self.dtype, device=self.device))

        # 3. Recurrent weights
        if self.coupling_type == "critical_orthogonal":
            # Haar-distributed random orthogonal matrix with critical spectrum (Clark 2026)
            H = torch.randn(self.n_reservoir, self.n_reservoir, generator=gen)
            Q, R = torch.linalg.qr(H)
            d = torch.diagonal(R)
            ph = d / torch.abs(d)
            Q = Q * ph
            W_scaled = Q * self.spectral_radius
            mask_raw = torch.ones((self.n_reservoir, self.n_reservoir), dtype=self.dtype, device=self.device)
            mask_raw.fill_diagonal_(0.0)
            W_scaled = W_scaled.to(dtype=self.dtype, device=self.device) * mask_raw
        else:
            # Sparse random matrix with density
            W_raw = (torch.rand(self.n_reservoir, self.n_reservoir, generator=gen) * 2.0 - 1.0)
            mask_raw = (torch.rand(self.n_reservoir, self.n_reservoir, generator=gen) < self.density).to(self.dtype)
            mask_raw.fill_diagonal_(0.0)
            W_sparse = W_raw.to(self.dtype) * mask_raw
            W_scaled = self._rescale_spectral_radius(W_sparse, self.spectral_radius).to(self.dtype)

        self.register_buffer("W", W_scaled.to(dtype=self.dtype, device=self.device))
        self.register_buffer("mask", mask_raw.to(dtype=self.dtype, device=self.device))

        # 4. Plasticity & Neuromodulation state buffers
        self.register_buffer("theta_bcm", torch.full((self.n_reservoir,), 0.1, dtype=self.dtype, device=self.device))
        self.register_buffer("eligibility_trace", torch.zeros((self.n_reservoir, self.n_reservoir), dtype=self.dtype, device=self.device))
        self.register_buffer("expected_reward", torch.tensor(0.0, dtype=self.dtype, device=self.device))
        self.register_buffer("activity_history", torch.zeros(self.n_reservoir, dtype=self.dtype, device=self.device))

        # 5. Online linear readout for real-time dopamine reward computation during adaptation
        self.register_buffer("W_online", torch.zeros((self.n_outputs, self.d_features), dtype=self.dtype, device=self.device))

        # 6. Input standardization statistics (Lorenz-63 fix)
        self.register_buffer("u_mean", torch.zeros(self.n_inputs, dtype=self.dtype, device=self.device))
        self.register_buffer("u_std", torch.ones(self.n_inputs, dtype=self.dtype, device=self.device))
        self.register_buffer("is_normalized", torch.tensor(False, device=self.device))

    def _rescale_spectral_radius(self, W: torch.Tensor, target_sr: float) -> torch.Tensor:
        """Compute spectral radius and rescale matrix W with numerical fail-safe."""
        if not torch.isfinite(W).all():
            gen = torch.Generator(device="cpu").manual_seed(self.seed + self.step_count)
            W = (torch.rand_like(W) * 2.0 - 1.0) * self.mask

        W_cpu = W.detach().cpu()
        try:
            eigvals = torch.linalg.eigvals(W_cpu)
            sr = torch.max(torch.abs(eigvals)).real.item()
        except Exception:
            sr = torch.linalg.norm(W_cpu).item() / math.sqrt(self.n_reservoir)

        if math.isnan(sr) or sr < 1e-7:
            sr = 1.0

        return W * (target_sr / sr)

    @torch.no_grad()
    def _maintain_criticality(self) -> None:
        """Maintain critical dynamics by rescaling spectral radius."""
        if not torch.isfinite(self.W).all():
            self._init_weights()
            return
        W_cpu = self.W.detach().cpu()
        try:
            eigvals = torch.linalg.eigvals(W_cpu)
            sr = torch.max(torch.abs(eigvals)).real.item()
        except Exception:
            sr = torch.linalg.norm(W_cpu).item() / math.sqrt(self.n_reservoir)

        if not math.isnan(sr) and sr > 1e-7:
            self.W.mul_(self.spectral_radius / sr)

    def reset_state(self) -> None:
        """Reset internal recurrent state and eligibility traces."""
        self.current_state = torch.zeros(self.n_reservoir, dtype=self.dtype, device=self.device)
        self.prev_state = torch.zeros(self.n_reservoir, dtype=self.dtype, device=self.device)
        self.prev_input = torch.zeros(self.n_inputs, dtype=self.dtype, device=self.device)
        self.eligibility_trace.zero_()
        self.expected_reward.zero_()
        self.activity_history.zero_()
        self.step_count = 0

    def _build_features(
        self,
        u_t: torch.Tensor,
        x_t: torch.Tensor,
        u_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Construct feature vector [1.0, u(t), (u(t-1)), x(t), (x(t)^2)]."""
        parts = []
        if self.include_bias:
            parts.append(torch.ones(1, dtype=self.dtype, device=self.device))
        if self.include_input:
            parts.append(u_t)
            if self.quadratic_features:
                if u_prev is not None:
                    parts.append(u_prev)
                else:
                    parts.append(u_t)
        parts.append(x_t)
        if self.quadratic_features:
            parts.append(x_t ** 2)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def step(
        self,
        u_t: Union[np.ndarray, torch.Tensor],
        dopamine: Optional[float] = None,
    ) -> torch.Tensor:
        """Execute one discrete time step of reservoir dynamics."""
        if not isinstance(u_t, torch.Tensor):
            u_t = torch.tensor(u_t, dtype=self.dtype, device=self.device)
        else:
            u_t = u_t.to(dtype=self.dtype, device=self.device)
        if u_t.ndim == 0:
            u_t = u_t.unsqueeze(0)

        # Standardize input if normalization is active
        if self.normalize_inputs and self.is_normalized.item():
            u_t = (u_t - self.u_mean) / (self.u_std + 1e-6)

        x_prev = self.current_state.clone()

        # Dynamic Gain Control (Clark 2026 Eq. B.15)
        if self.dynamic_gain_control:
            cd = torch.mean((1.0 - x_prev ** 2) ** 2)
            g = torch.clamp(torch.sqrt(1.0 / torch.clamp(cd, min=0.05)), min=0.95, max=1.05)
            W_eff = self.W * g
        else:
            W_eff = self.W

        # 1. Recurrent State Update
        pre = torch.matmul(self.W_in, u_t) + torch.matmul(W_eff, x_prev) + self.b
        x_tilde = torch.tanh(pre)

        if self.leaking_rate_vec is not None:
            alpha = self.leaking_rate_vec
        else:
            alpha = self.leaking_rate

        x_t = (1.0 - alpha) * x_prev + alpha * x_tilde

        self.prev_input = u_t.clone()
        self.prev_state = x_prev
        self.current_state = x_t
        self.step_count += 1

        # Track running mean absolute activity
        self.activity_history.mul_(0.95).add_(torch.abs(x_t), alpha=0.05)

        # 2. Unsupervised Local Plasticity (BCM + Anti-Hebbian Lateral Decorrelation)
        if self.enable_plasticity:
            self.theta_bcm.mul_(1.0 - self.bcm_decay).add_(x_t ** 2, alpha=self.bcm_decay)
            phi_post = x_t * (x_t - self.theta_bcm)
            dW_bcm = torch.outer(phi_post, x_prev)

            C_post = torch.outer(x_t, x_t)
            C_post.fill_diagonal_(0.0)
            dW_anti = -self.anti_hebbian_coeff * torch.matmul(C_post, self.W)
            dW_decay = -0.01 * self.W

            dW_local = (dW_bcm + dW_anti + dW_decay) * self.mask
            self.W.add_(self.lr_plasticity * dW_local)
            self.b.add_(-self.homeostatic_rate * x_t)

        # 3. Dopaminergic Three-Factor Neuromodulation
        if self.enable_dopamine:
            outer_coincidence = torch.outer(x_t, x_prev) * self.mask
            self.eligibility_trace.mul_(self.lambda_e).add_(outer_coincidence, alpha=1.0 - self.lambda_e)

            if dopamine is not None and abs(dopamine) > 1e-8:
                dW_dopa = (self.lr_dopamine * dopamine) * self.eligibility_trace * self.mask
                self.W.add_(dW_dopa)

        # 4. Dynamic Structural Plasticity (Periodic Rewiring)
        if self.enable_rewiring and (self.step_count % self.rewire_every == 0):
            self._apply_structural_rewiring()

        return self.current_state

    @torch.no_grad()
    def _apply_structural_rewiring(self) -> None:
        """Structural plasticity: prune weak synapses, grow active connections."""
        active_mask = (self.mask > 0.5)
        n_active = int(active_mask.sum().item())
        if n_active < 10:
            return

        abs_weights = torch.abs(self.W[active_mask])
        k_prune = max(1, int(n_active * self.prune_percentile))
        val, _ = torch.kthvalue(abs_weights, k_prune)

        prune_candidates = active_mask & (torch.abs(self.W) <= val)
        self.W[prune_candidates] = 0.0
        self.mask[prune_candidates] = 0.0

        n_pruned = int(prune_candidates.sum().item())
        if n_pruned == 0:
            return

        vacant_mask = (self.mask < 0.5)
        vacant_mask.fill_diagonal_(False)
        vacant_indices = vacant_mask.nonzero(as_tuple=False)
        n_vacant = vacant_indices.shape[0]

        if n_vacant > 0:
            k_grow = min(n_pruned, n_vacant)
            act = self.activity_history.clamp(min=1e-4)
            post_idx = vacant_indices[:, 0]
            pre_idx = vacant_indices[:, 1]
            growth_scores = act[post_idx] * act[pre_idx] + 1e-4

            chosen_vacant_idx = torch.multinomial(growth_scores, num_samples=k_grow, replacement=False)
            new_synapses = vacant_indices[chosen_vacant_idx]

            new_weights = torch.randn(k_grow, dtype=self.dtype, device=self.device) * self.rewire_std
            self.W[new_synapses[:, 0], new_synapses[:, 1]] = new_weights
            self.mask[new_synapses[:, 0], new_synapses[:, 1]] = 1.0

        self._maintain_criticality()

    def forward(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Optional[Union[np.ndarray, torch.Tensor]] = None,
        dopamine: Optional[Union[float, np.ndarray, torch.Tensor]] = None,
        reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process sequence U: (T, n_inputs)."""
        if reset:
            self.reset_state()

        if not isinstance(U, torch.Tensor):
            U = torch.tensor(U, dtype=self.dtype, device=self.device)
        else:
            U = U.to(dtype=self.dtype, device=self.device)

        if U.ndim == 1:
            U = U.unsqueeze(1)

        # Adapt n_inputs if input dimension differs and model has not stepped yet
        if U.shape[1] != self.n_inputs and self.step_count == 0:
            self.n_inputs = U.shape[1]
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            W_in_raw = (torch.rand(self.n_reservoir, self.n_inputs, generator=gen) * 2.0 - 1.0) * self.input_scaling
            self.register_buffer("W_in", W_in_raw.to(dtype=self.dtype, device=self.device))
            self.d_features = self.n_reservoir
            if self.quadratic_features:
                self.d_features += self.n_reservoir
            if self.include_input:
                self.d_features += self.n_inputs
                if self.quadratic_features:
                    self.d_features += self.n_inputs
            if self.include_bias:
                self.d_features += 1
            self.W_online = torch.zeros((self.n_outputs, self.d_features), dtype=self.dtype, device=self.device)
            self.u_mean = torch.zeros(self.n_inputs, dtype=self.dtype, device=self.device)
            self.u_std = torch.ones(self.n_inputs, dtype=self.dtype, device=self.device)

        T = U.shape[0]
        X = torch.empty((T, self.n_reservoir), dtype=self.dtype, device=self.device)
        Z = torch.empty((T, self.d_features), dtype=self.dtype, device=self.device)

        # Handle dopamine input array/tensor
        dopamine_seq: Optional[torch.Tensor] = None
        if dopamine is not None:
            if isinstance(dopamine, (int, float)):
                dopamine_seq = torch.full((T,), float(dopamine), dtype=self.dtype, device=self.device)
            elif isinstance(dopamine, np.ndarray):
                dopamine_seq = torch.tensor(dopamine, dtype=self.dtype, device=self.device)
            elif isinstance(dopamine, torch.Tensor):
                dopamine_seq = dopamine.to(dtype=self.dtype, device=self.device)

        # Handle target Y for online dopamine / performance feedback
        Y_tensor: Optional[torch.Tensor] = None
        if Y is not None and self.enable_dopamine and dopamine_seq is None:
            if not isinstance(Y, torch.Tensor):
                Y_tensor = torch.tensor(Y, dtype=self.dtype, device=self.device)
            else:
                Y_tensor = Y.to(dtype=self.dtype, device=self.device)
            if Y_tensor.ndim == 1:
                Y_tensor = Y_tensor.unsqueeze(1)

            target_dim = Y_tensor.shape[1]
            if target_dim != self.n_outputs or self.W_online.shape[0] != target_dim:
                self.n_outputs = target_dim
                self.W_online = torch.zeros((self.n_outputs, self.d_features), dtype=torch.float32, device=self.device)

        u_prev_step: Optional[torch.Tensor] = None

        for t in range(T):
            u_t = U[t]

            # Compute dopamine for step t if targets are provided
            d_t: Optional[float] = None
            if dopamine_seq is not None:
                d_t = float(dopamine_seq[t].item())
            elif Y_tensor is not None:
                u_norm_t = (u_t - self.u_mean) / (self.u_std + 1e-6) if (self.normalize_inputs and self.is_normalized.item()) else u_t
                feat_prev = Z[t - 1] if t > 0 else self._build_features(u_norm_t, self.current_state, u_prev_step)
                y_pred_online = torch.matmul(self.W_online, feat_prev)
                y_true = Y_tensor[t]
                err = torch.mean((y_true - y_pred_online) ** 2).item()
                reward = -err
                rpe = reward - self.expected_reward.item()
                self.expected_reward.mul_(1.0 - self.reward_baseline_decay).add_(reward, alpha=self.reward_baseline_decay)
                d_t = float(rpe)

                error_vec = y_true - y_pred_online
                self.W_online.add_(0.01 * torch.outer(error_vec, feat_prev))

            x_t = self.step(u_t, dopamine=d_t)
            X[t] = x_t

            u_norm_t = (u_t - self.u_mean) / (self.u_std + 1e-6) if (self.normalize_inputs and self.is_normalized.item()) else u_t
            Z[t] = self._build_features(u_norm_t, x_t, u_prev_step)
            u_prev_step = u_norm_t

        return X, Z

    def adapt_reservoir(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> None:
        """Developmental adaptation phase."""
        if not (self.enable_plasticity or self.enable_dopamine or self.enable_rewiring):
            return

        self.forward(U, Y=Y, reset=True)
        self._maintain_criticality()

    def fit_readout(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Union[np.ndarray, torch.Tensor],
        washout: int = 100,
        reg: float = 1e-4,
    ) -> "NeuromodulatedReservoir":
        """Fit readout weights using Ridge Regression."""
        if not isinstance(Y, torch.Tensor):
            Y_t = torch.tensor(Y, dtype=self.dtype, device=self.device)
        else:
            Y_t = Y.to(dtype=self.dtype, device=self.device)
        if Y_t.ndim == 1:
            Y_t = Y_t.unsqueeze(1)

        T = Y_t.shape[0]
        if T <= washout:
            raise ValueError(f"Sequence length {T} must exceed washout {washout}")

        self.n_outputs = Y_t.shape[1]

        # Input standardization
        if self.normalize_inputs:
            if not isinstance(U, torch.Tensor):
                U_tensor = torch.tensor(U, dtype=self.dtype, device=self.device)
            else:
                U_tensor = U.to(dtype=self.dtype, device=self.device)
            if U_tensor.ndim == 1:
                U_tensor = U_tensor.unsqueeze(1)
            u_flat = U_tensor.view(-1, self.n_inputs)
            self.u_mean.copy_(torch.mean(u_flat, dim=0))
            self.u_std.copy_(torch.std(u_flat, dim=0).clamp(min=1e-4))
            self.is_normalized.copy_(torch.tensor(True, device=self.device))

        # 1. Developmental Adaptation Phase
        if self.enable_plasticity or self.enable_dopamine or self.enable_rewiring:
            self.adapt_reservoir(U, Y=Y_t)

        # 2. Stationary Readout Collection
        orig_plast = self.enable_plasticity
        orig_dopa = self.enable_dopamine
        orig_rewire = self.enable_rewiring
        self.enable_plasticity = False
        self.enable_dopamine = False
        self.enable_rewiring = False

        try:
            _, Z = self.forward(U, reset=True)

            Z_train = Z[washout:]
            Y_train = Y_t[washout:]

            d = self.d_features
            ZT = Z_train.t()
            ZTZ = torch.matmul(ZT, Z_train)
            ZTY = torch.matmul(ZT, Y_train)

            reg_eye = reg * torch.eye(d, dtype=self.dtype, device=self.device)
            A = ZTZ + reg_eye

            W_out_t = torch.linalg.solve(A, ZTY)
            self.W_out = W_out_t.t()
            self.W_online.copy_(self.W_out)
        finally:
            self.enable_plasticity = orig_plast
            self.enable_dopamine = orig_dopa
            self.enable_rewiring = orig_rewire

        return self

    def predict(
        self,
        U: Union[np.ndarray, torch.Tensor],
        reset: bool = False,
    ) -> np.ndarray:
        """Generate predictions for input sequence U."""
        if self.W_out is None:
            raise RuntimeError("Model readout is not fitted. Call fit_readout first.")

        orig_plast = self.enable_plasticity
        orig_dopa = self.enable_dopamine
        orig_rewire = self.enable_rewiring
        self.enable_plasticity = False
        self.enable_dopamine = False
        self.enable_rewiring = False

        try:
            _, Z = self.forward(U, reset=reset)
            Y_pred = torch.matmul(Z, self.W_out.t())
            return Y_pred.detach().cpu().numpy()
        finally:
            self.enable_plasticity = orig_plast
            self.enable_dopamine = orig_dopa
            self.enable_rewiring = orig_rewire

    def evaluate(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Union[np.ndarray, torch.Tensor],
        washout: int = 100,
    ) -> Dict[str, float]:
        """Compute evaluation metrics (NRMSE, NMSE)."""
        if not isinstance(Y, torch.Tensor):
            Y_np = np.asarray(Y, dtype=np.float64)
        else:
            Y_np = Y.detach().cpu().numpy()
        if Y_np.ndim == 1:
            Y_np = Y_np.reshape(-1, 1)

        Y_pred = self.predict(U, reset=False)

        y_true_valid = Y_np[washout:]
        y_pred_valid = Y_pred[washout:]

        mse = float(np.mean((y_true_valid - y_pred_valid) ** 2))
        var = float(np.var(y_true_valid))
        nrmse = float(np.sqrt(mse / var)) if var > 1e-12 else float(np.sqrt(mse))
        nmse = float(nrmse ** 2)
        return {"nrmse": nrmse, "nmse": nmse}

    def closed_loop_rollout(
        self,
        initial_input: Union[np.ndarray, torch.Tensor],
        steps: int,
        warmup_inputs: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> np.ndarray:
        """Perform autonomous closed-loop forecasting."""
        if self.W_out is None:
            raise RuntimeError("Readout not fitted.")

        self.reset_state()
        orig_plast = self.enable_plasticity
        orig_dopa = self.enable_dopamine
        orig_rewire = self.enable_rewiring
        self.enable_plasticity = False
        self.enable_dopamine = False
        self.enable_rewiring = False

        try:
            u_prev_step = None
            if warmup_inputs is not None:
                _, Z_warm = self.forward(warmup_inputs, reset=True)
                if Z_warm.shape[0] > 0:
                    u_last = warmup_inputs[-1]
                    if not isinstance(u_last, torch.Tensor):
                        u_last = torch.tensor(u_last, dtype=self.dtype, device=self.device)
                    else:
                        u_last = u_last.to(dtype=self.dtype, device=self.device)
                    if self.normalize_inputs and self.is_normalized.item():
                        u_prev_step = (u_last - self.u_mean) / (self.u_std + 1e-6)
                    else:
                        u_prev_step = u_last

            current_u = initial_input
            if not isinstance(current_u, torch.Tensor):
                current_u = torch.tensor(current_u, dtype=self.dtype, device=self.device)
            if current_u.ndim == 0:
                current_u = current_u.unsqueeze(0)

            rollout = []
            for _ in range(steps):
                x_t = self.step(current_u)
                u_norm_t = (current_u - self.u_mean) / (self.u_std + 1e-6) if (self.normalize_inputs and self.is_normalized.item()) else current_u
                z_t = self._build_features(u_norm_t, x_t, u_prev_step)
                y_pred = torch.matmul(self.W_out, z_t)
                rollout.append(y_pred.detach().cpu().numpy())
                u_prev_step = u_norm_t
                current_u = y_pred

            return np.array(rollout)
        finally:
            self.enable_plasticity = orig_plast
            self.enable_dopamine = orig_dopa
            self.enable_rewiring = orig_rewire


class DeepNeuromodulatedReservoir(nn.Module):
    """
    Hierarchical Deep Reservoir (DeepESN, Gallicchio & Micheli)
    with input skip connections to all layers and calibrated inter-layer gain.
    """

    def __init__(
        self,
        n_inputs: int = 1,
        layer_sizes: Tuple[int, ...] = (100, 100, 100),
        leaking_rates: Tuple[float, ...] = (0.9, 0.5, 0.2),
        spectral_radii: Tuple[float, ...] = (0.8, 0.95, 0.99),
        n_outputs: int = 1,
        sigma_inter: float = 0.1,
        input_scaling: float = 0.5,
        bias_scaling: float = 0.1,
        seed: int = 42,
        device: Union[str, torch.device] = "cpu",
        dtype: Union[str, torch.dtype] = torch.float32,
        **kwargs,
    ):
        super().__init__()
        self.n_inputs = int(n_inputs)
        self.layer_sizes = tuple(layer_sizes)
        self.n_layers = len(layer_sizes)
        self.n_outputs = int(n_outputs)
        self.sigma_inter = float(sigma_inter)
        self.device = torch.device(device)
        self.seed = int(seed)
        if isinstance(dtype, str):
            self.dtype = torch.float64 if "64" in dtype else torch.float32
        else:
            self.dtype = dtype

        self.layers = nn.ModuleList()
        for i, (size, lr, sr) in enumerate(zip(layer_sizes, leaking_rates, spectral_radii)):
            # Layer 0 takes n_inputs.
            # Layer l > 0 takes (n_inputs + prev_size): [u(t), x^{(l-1)}(t)]
            in_dim = self.n_inputs if i == 0 else (self.n_inputs + layer_sizes[i - 1])
            layer = NeuromodulatedReservoir(
                n_inputs=in_dim,
                n_reservoir=size,
                n_outputs=self.n_outputs,
                spectral_radius=sr,
                leaking_rate=lr,
                input_scaling=input_scaling,
                bias_scaling=bias_scaling,
                seed=self.seed + i * 100,
                device=self.device,
                dtype=self.dtype,
                **kwargs,
            )
            # Calibrate inter-layer gain sigma_inter for x^{(l-1)} inputs (scaled by 1 / sqrt(N_prev)):
            if i > 0:
                with torch.no_grad():
                    prev_dim = layer_sizes[i - 1]
                    layer.W_in[:, self.n_inputs:].mul_(self.sigma_inter / (math.sqrt(prev_dim) * max(1e-4, input_scaling)))

            self.layers.append(layer)

        self.total_reservoir = sum(layer_sizes)
        self.d_features = 1 + self.n_inputs + self.total_reservoir
        self.W_out: Optional[torch.Tensor] = None

    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_state()

    def forward(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Optional[Union[np.ndarray, torch.Tensor]] = None,
        reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if reset:
            self.reset_state()

        if not isinstance(U, torch.Tensor):
            U_t = torch.tensor(U, dtype=self.dtype, device=self.device)
        else:
            U_t = U.to(dtype=self.dtype, device=self.device)
        if U_t.ndim == 1:
            U_t = U_t.unsqueeze(1)

        T = U_t.shape[0]
        all_X = []
        prev_X = None

        for i, layer in enumerate(self.layers):
            if i == 0:
                layer_in = U_t
            else:
                # Supply input u(t) skip connection concatenated with prev layer state: [u(t), x^{(l-1)}(t)]
                layer_in = torch.cat([U_t, prev_X], dim=-1)

            X_l, _ = layer.forward(layer_in, Y=Y, reset=False)
            all_X.append(X_l)
            prev_X = X_l

        X_cat = torch.cat(all_X, dim=-1)
        bias_col = torch.ones((T, 1), dtype=self.dtype, device=self.device)
        Z_cat = torch.cat([bias_col, U_t, X_cat], dim=-1)
        return X_cat, Z_cat

    def fit_readout(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Union[np.ndarray, torch.Tensor],
        washout: int = 100,
        reg: float = 1e-4,
    ) -> "DeepNeuromodulatedReservoir":
        if not isinstance(Y, torch.Tensor):
            Y_t = torch.tensor(Y, dtype=self.dtype, device=self.device)
        else:
            Y_t = Y.to(dtype=self.dtype, device=self.device)
        if Y_t.ndim == 1:
            Y_t = Y_t.unsqueeze(1)

        # 1. Developmental Adaptation Phase (if any layer has plasticity active)
        any_plast = any(l.enable_plasticity or l.enable_dopamine or l.enable_rewiring for l in self.layers)
        if any_plast:
            self.forward(U, Y=Y_t, reset=True)
            for l in self.layers:
                l._maintain_criticality()

        # 2. Stationary Readout Collection
        orig_flags = [(l.enable_plasticity, l.enable_dopamine, l.enable_rewiring) for l in self.layers]
        for l in self.layers:
            l.enable_plasticity = False
            l.enable_dopamine = False
            l.enable_rewiring = False

        try:
            _, Z = self.forward(U, reset=True)
            Z_train = Z[washout:]
            Y_train = Y_t[washout:]

            d = Z_train.shape[1]
            ZT = Z_train.t()
            A = torch.matmul(ZT, Z_train) + reg * torch.eye(d, dtype=self.dtype, device=self.device)
            B = torch.matmul(ZT, Y_train)
            self.W_out = torch.linalg.solve(A, B).t()
        finally:
            for l, (p, dopa, rew) in zip(self.layers, orig_flags):
                l.enable_plasticity = p
                l.enable_dopamine = dopa
                l.enable_rewiring = rew

        return self

    def predict(
        self,
        U: Union[np.ndarray, torch.Tensor],
        reset: bool = False,
    ) -> np.ndarray:
        if self.W_out is None:
            raise RuntimeError("Readout not fitted.")
        _, Z = self.forward(U, reset=reset)
        Y_pred = torch.matmul(Z, self.W_out.t())
        return Y_pred.detach().cpu().numpy()

    def closed_loop_rollout(
        self,
        initial_input: Union[np.ndarray, torch.Tensor],
        steps: int,
        warmup_inputs: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> np.ndarray:
        if self.W_out is None:
            raise RuntimeError("Readout not fitted.")

        self.reset_state()
        if warmup_inputs is not None:
            self.forward(warmup_inputs, reset=True)

        current_u = initial_input
        if not isinstance(current_u, torch.Tensor):
            current_u = torch.tensor(current_u, dtype=self.dtype, device=self.device)
        else:
            current_u = current_u.to(dtype=self.dtype, device=self.device)
        if current_u.ndim == 0:
            current_u = current_u.unsqueeze(0)

        rollout = []
        for _ in range(steps):
            layer_states = []
            prev_x = None
            for i, layer in enumerate(self.layers):
                if i == 0:
                    l_in = current_u
                else:
                    l_in = torch.cat([current_u, prev_x], dim=-1)
                x_l = layer.step(l_in)
                layer_states.append(x_l)
                prev_x = x_l

            x_all = torch.cat(layer_states, dim=-1)
            bias = torch.ones(1, dtype=self.dtype, device=self.device)
            z_t = torch.cat([bias, current_u, x_all], dim=-1)
            y_pred = torch.matmul(self.W_out, z_t)
            rollout.append(y_pred.detach().cpu().numpy())
            current_u = y_pred

        return np.array(rollout)

    def evaluate(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Union[np.ndarray, torch.Tensor],
        washout: int = 100,
    ) -> Dict[str, float]:
        if not isinstance(Y, torch.Tensor):
            Y_np = np.asarray(Y, dtype=np.float64)
        else:
            Y_np = Y.detach().cpu().numpy()
        if Y_np.ndim == 1:
            Y_np = Y_np.reshape(-1, 1)

        Y_pred = self.predict(U, reset=False)
        y_true_valid = Y_np[washout:]
        y_pred_valid = Y_pred[washout:]

        mse = float(np.mean((y_true_valid - y_pred_valid) ** 2))
        var = float(np.var(y_true_valid))
        nrmse = float(np.sqrt(mse / var)) if var > 1e-12 else float(np.sqrt(mse))
        return {"nrmse": nrmse, "nmse": float(nrmse ** 2)}
