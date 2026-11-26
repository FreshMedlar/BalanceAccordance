"""
Path C: Multi-Head Prime-Phase Subspace Reservoir (100% Gradient-Free, Single Layer)
=====================================================================================

Theoretical Foundation:
-----------------------
In standard recurrent reservoirs (ESNs), recurrent weight matrices with Gaussian or
uniform random entries suffer from random phase collisions, circular-law eigenvalue
damping, and destructive modal interference. Modes with close or harmonically aliased
frequencies interfere, causing memory dissipation and limiting linear memory capacity
(MC << N) and chaotic trajectory tracking.

The Multi-Head Prime-Phase Subspace Reservoir solves this through:
1. Multi-Head Subspace Partitioning:
   The total reservoir state x(t) in R^N is partitioned into H independent heads:
   x(t) = [x^(1)(t), x^(2)(t), ..., x^(H)(t)] with N = sum_{h=1}^H N_h.
2. Block-Diagonal Orthogonal Recurrence:
   The recurrent matrix W is strictly block-diagonal:
   W = block_diag(W_1, W_2, ..., W_H), where each W_h in O(N_h).
   Within each head h, the recurrence is structured as 2D Givens rotation blocks:
   R(theta_{h,k}) = [[cos(theta_{h,k}), -sin(theta_{h,k})],
                     [sin(theta_{h,k}),  cos(theta_{h,k})]]
   with optional random orthogonal basis rotation Q_h in O(N_h):
   W_h = Q_h @ diag(R_1, ..., R_M) @ Q_h^T.
3. Mutually Prime Rotation Periods (Chinese Remainder Theorem - CRT):
   Each head h is assigned a distinct prime period p_h.
   By selecting p_h >= 2 * M_h + 1 (where M_h = floor(N_h/2)), all rotation angles
   theta_{h,k} = 2*pi*k / p_h for k = 1 ... M_h are strictly distinct and non-degenerate.
   Because gcd(p_i, p_j) = 1 for all i != j, the Chinese Remainder Theorem guarantees
   that the joint multi-head recurrence period is:
       T_recurrence = lcm(p_1, ..., p_H) = prod_{h=1}^H p_h >> 10^8 steps.
   Phase collisions and destructive modal interference across heads are eliminated!
4. Multi-Timescale Head Matching:
   Each head can possess an adaptive timescale / leaking rate alpha_h matched to its
   prime period (slower prime periods -> slower leaking rates, faster prime -> faster).
5. 100% Gradient-Free & Single Layer:
   No backpropagation, no gradient descent. States are harvested and readout is solved
   in closed-form via Tikhonov ridge regression.
"""

import math
from typing import List, Optional, Tuple, Union, Dict, Any

import numpy as np
import torch
import torch.nn as nn


def get_primes_greater_than_or_equal(min_val: int, count: int) -> List[int]:
    """Return `count` consecutive prime numbers starting from >= min_val."""
    primes: List[int] = []
    candidate = max(2, min_val)
    while len(primes) < count:
        is_prime = True
        limit = int(math.isqrt(candidate)) + 1
        for p in range(2, limit):
            if candidate % p == 0:
                is_prime = False
                break
        if is_prime:
            primes.append(candidate)
        candidate += 1
    return primes


def get_first_n_primes(n: int) -> List[int]:
    """Return the first n prime numbers."""
    return get_primes_greater_than_or_equal(2, n)


def build_prime_phase_orthogonal_block(
    n_dim: int,
    prime_period: int,
    spectral_radius: float = 1.0,
    mix_basis: bool = True,
    generator: Optional[torch.Generator] = None,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Constructs an orthogonal matrix W_h in R^{n_dim x n_dim} with eigenvalues
    distributed precisely on the circle |mu| = spectral_radius with prime-period
    phase angles theta_k = 2*pi*k / prime_period.
    """
    W = torch.zeros((n_dim, n_dim), dtype=dtype, device=device)
    n_pairs = n_dim // 2

    # Fill 2x2 rotation blocks with distinct prime harmonic angles
    for k in range(n_pairs):
        # Distinct harmonic angle
        angle = 2.0 * math.pi * ((k % prime_period) + 1) / float(prime_period)
        c = math.cos(angle)
        s = math.sin(angle)
        i = 2 * k
        W[i, i] = c
        W[i, i + 1] = -s
        W[i + 1, i] = s
        W[i + 1, i + 1] = c

    # If odd dimension, set last diagonal element to +/- 1
    if n_dim % 2 == 1:
        W[-1, -1] = 1.0

    if mix_basis and n_dim > 1:
        # Generate random orthogonal matrix Q via QR decomposition
        H = torch.randn((n_dim, n_dim), generator=generator, dtype=dtype, device=device)
        Q, R = torch.linalg.qr(H)
        d = torch.diagonal(R)
        ph = d.sign()
        ph[ph == 0] = 1.0
        Q = Q * ph.unsqueeze(0)
        # Similarity transformation: preserves exact eigenvalues while rotating basis
        W = Q @ W @ Q.T

    if spectral_radius != 1.0:
        W = W * spectral_radius

    return W


class MultiHeadPrimePhaseReservoir(nn.Module):
    """
    Multi-Head Prime-Phase Subspace Reservoir (Gradient-Free).

    Parameters:
    -----------
    n_inputs : int
        Dimensionality of input signal u(t).
    n_reservoir : int
        Total reservoir dimension N.
    n_outputs : int
        Dimensionality of target output y(t).
    n_heads : int
        Number of orthogonal prime-phase heads H. Default is 5.
    prime_periods : Optional[List[int]]
        Explicit prime periods [p_1, ..., p_H]. If None, primes are automatically chosen
        greater than 2 * max(head_dims) to guarantee strictly non-degenerate harmonic modes.
    spectral_radius : float
        Spectral radius rho for recurrence matrices. Default is 0.95.
    leaking_rate : Union[float, Tuple[float, float], List[float]]
        Leaking rate alpha. Can be a single float (uniform), a tuple (min_alpha, max_alpha)
        distributed across heads, or a list of H floats. Default is 0.8.
    input_scaling : float
        Scaling factor for input matrix W_in. Default is 0.2.
    bias_scaling : float
        Scaling factor for bias vector b. Default is 0.1.
    activation : str
        Activation function: 'tanh', 'linear', or 'leaky_tanh'. Default is 'tanh'.
    mix_basis : bool
        Whether to apply Haar random orthogonal rotation Q_h to each head. Default is True.
    normalize_inputs : bool
        Whether to auto-standardize multivariate inputs during fitting. Default is False.
    quadratic_features : bool
        Whether to expand readout feature vector with [1, u(t), u(t-1), x(t), x(t)^2]. Default is False.
    dtype : torch.dtype
        Tensor data type: torch.float32 or torch.float64. Default is torch.float32.
    device : str or torch.device
        Computation device. Default is 'cpu'.
    seed : Optional[int]
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_inputs: int = 1,
        n_reservoir: int = 300,
        n_outputs: int = 1,
        n_heads: int = 5,
        prime_periods: Optional[List[int]] = None,
        spectral_radius: float = 0.95,
        leaking_rate: Union[float, Tuple[float, float], List[float]] = 0.8,
        input_scaling: float = 0.2,
        bias_scaling: float = 0.1,
        activation: str = "tanh",
        mix_basis: bool = True,
        normalize_inputs: bool = False,
        quadratic_features: bool = False,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
        seed: Optional[int] = 42,
    ):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_reservoir = n_reservoir
        self.n_outputs = n_outputs
        self.n_heads = n_heads
        self.spectral_radius = spectral_radius
        self.input_scaling = input_scaling
        self.bias_scaling = bias_scaling
        self.activation = activation
        self.mix_basis = mix_basis
        self.normalize_inputs = normalize_inputs
        self.quadratic_features = quadratic_features
        self.dtype = dtype
        self.device = torch.device(device) if isinstance(device, str) else device

        # Generator for deterministic initialization
        self.generator = torch.Generator(device=self.device)
        if seed is not None:
            self.generator.manual_seed(seed)

        # 1. Allocate head dimensions
        base_head_dim = n_reservoir // n_heads
        remainder = n_reservoir % n_heads
        self.head_dims: List[int] = [
            base_head_dim + (1 if h < remainder else 0) for h in range(n_heads)
        ]

        # 2. Select prime periods (Chinese Remainder Theorem)
        # To avoid mode degeneracy, each prime p_h should exceed 2 * floor(dim_h / 2) + 1
        max_dim = max(self.head_dims)
        min_prime_threshold = max(3, 2 * (max_dim // 2) + 1)

        if prime_periods is not None:
            if len(prime_periods) != n_heads:
                raise ValueError(f"prime_periods length ({len(prime_periods)}) must match n_heads ({n_heads})")
            self.prime_periods = list(prime_periods)
        else:
            self.prime_periods = get_primes_greater_than_or_equal(min_prime_threshold, n_heads)

        # Compute theoretical recurrence period by Chinese Remainder Theorem
        self.crt_recurrence_period = math.prod(self.prime_periods)

        # 3. Leaking rates per head
        if isinstance(leaking_rate, (list, tuple)):
            if len(leaking_rate) == 2 and not isinstance(leaking_rate, list):
                alpha_min, alpha_max = leaking_rate
                alphas = torch.logspace(
                    math.log10(alpha_min),
                    math.log10(alpha_max),
                    steps=n_heads,
                    dtype=self.dtype,
                    device=self.device,
                ).tolist()
                self.head_leaking_rates = alphas
            elif len(leaking_rate) == n_heads:
                self.head_leaking_rates = [float(a) for a in leaking_rate]
            else:
                raise ValueError(f"leaking_rate tuple/list of invalid length: {len(leaking_rate)}")
        else:
            self.head_leaking_rates = [float(leaking_rate)] * n_heads

        # 4. Construct block-diagonal recurrent matrix W
        W_blocks = []
        for h, (dim_h, p_h) in enumerate(zip(self.head_dims, self.prime_periods)):
            W_h = build_prime_phase_orthogonal_block(
                n_dim=dim_h,
                prime_period=p_h,
                spectral_radius=spectral_radius,
                mix_basis=mix_basis,
                generator=self.generator,
                dtype=self.dtype,
                device=self.device,
            )
            W_blocks.append(W_h)

        # Assemble full block-diagonal W
        self.register_buffer("W", torch.block_diag(*W_blocks))

        # Vectorized leaking rate across all N units
        alpha_vec = []
        for h, dim_h in enumerate(self.head_dims):
            alpha_vec.extend([self.head_leaking_rates[h]] * dim_h)
        self.register_buffer("alpha_vector", torch.tensor(alpha_vec, dtype=self.dtype, device=self.device).unsqueeze(0))

        # 5. Input weights: Uniform[-input_scaling, input_scaling]
        W_in = (
            torch.rand((n_reservoir, n_inputs), generator=self.generator, dtype=self.dtype, device=self.device) * 2.0 - 1.0
        ) * self.input_scaling
        self.register_buffer("W_in", W_in)

        # Bias vector: Uniform[-bias_scaling, bias_scaling]
        if self.bias_scaling > 0:
            b = (
                torch.rand((1, n_reservoir), generator=self.generator, dtype=self.dtype, device=self.device) * 2.0 - 1.0
            ) * self.bias_scaling
        else:
            b = torch.zeros((1, n_reservoir), dtype=self.dtype, device=self.device)
        self.register_buffer("bias", b)

        # State vector
        self.register_buffer("x", torch.zeros((1, n_reservoir), dtype=self.dtype, device=self.device))

        # 6. Readout weights (fit via Ridge regression)
        # Linear feature dim: 1 (bias) + d_in + N
        # Quadratic feature dim: 1 + 2*d_in + 2*N
        if self.quadratic_features:
            self.readout_dim = 1 + 2 * n_inputs + 2 * n_reservoir
        else:
            self.readout_dim = 1 + n_inputs + n_reservoir
        self.register_buffer("W_out", torch.zeros((n_outputs, self.readout_dim), dtype=self.dtype, device=self.device))

        # Input standardization statistics
        self.register_buffer("u_mean", torch.zeros(n_inputs, dtype=self.dtype, device=self.device))
        self.register_buffer("u_std", torch.ones(n_inputs, dtype=self.dtype, device=self.device))
        self.is_fitted = False

    def reset_state(self) -> None:
        """Reset internal reservoir state to zero."""
        self.x.zero_()

    def get_head_states(self, state: torch.Tensor) -> List[torch.Tensor]:
        """Split a full state vector or batch x in R^{... x N} into individual head states."""
        splits = []
        idx = 0
        for dim_h in self.head_dims:
            splits.append(state[..., idx : idx + dim_h])
            idx += dim_h
        return splits

    def step(self, u_t: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Advance reservoir state by one discrete timestep using internal state self.x:
        x(t) = (1 - alpha) * x(t-1) + alpha * f(W x(t-1) + W_in u(t) + b)
        """
        if not isinstance(u_t, torch.Tensor):
            u_t = torch.tensor(u_t, dtype=self.dtype, device=self.device)
        else:
            u_t = u_t.to(dtype=self.dtype, device=self.device)
        if u_t.ndim == 1:
            u_t = u_t.unsqueeze(0)

        if self.normalize_inputs and self.is_fitted:
            u_t = (u_t - self.u_mean) / (self.u_std + 1e-8)

        # Pre-activation: W is block diagonal (N x N)
        rec_term = self.x @ self.W.T  # (1, N)
        in_term = u_t @ self.W_in.T  # (1, N)
        pre_act = rec_term + in_term + self.bias

        # Activation
        if self.activation == "tanh":
            f_act = torch.tanh(pre_act)
        elif self.activation == "linear":
            f_act = pre_act
        elif self.activation == "leaky_tanh":
            f_act = torch.tanh(pre_act)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

        # Leaky integration
        self.x = (1.0 - self.alpha_vector) * self.x + self.alpha_vector * f_act
        return self.x

    def forward(
        self,
        U: Union[np.ndarray, torch.Tensor],
        reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Drive reservoir with sequence inputs U (T x d_in) and collect states and features.

        Returns:
        --------
        X : torch.Tensor of shape (T, N)
        Z : torch.Tensor of shape (T, readout_dim)
        """
        if reset:
            self.reset_state()

        if not isinstance(U, torch.Tensor):
            U = torch.tensor(U, dtype=self.dtype, device=self.device)
        else:
            U = U.to(dtype=self.dtype, device=self.device)
        if U.ndim == 1:
            U = U.unsqueeze(1)

        T = U.shape[0]
        X = torch.empty((T, self.n_reservoir), dtype=self.dtype, device=self.device)
        Z = torch.empty((T, self.readout_dim), dtype=self.dtype, device=self.device)

        u_prev_step = U[0:1]
        for t in range(T):
            u_t = U[t : t + 1]
            x_t = self.step(u_t)
            X[t] = x_t[0]

            # Build feature vector
            ones = torch.ones((1, 1), dtype=self.dtype, device=self.device)
            if not self.quadratic_features:
                z_t = torch.cat([ones, u_t, x_t], dim=1)
            else:
                z_t = torch.cat([ones, u_t, u_prev_step, x_t, x_t**2], dim=1)
            Z[t] = z_t[0]
            u_prev_step = u_t

        return X, Z

    def harvest_states(
        self,
        inputs: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        warmup: int = 100,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience method returning harvested states and inputs after warmup."""
        if initial_state is not None:
            self.x = initial_state.clone()
        X, _ = self.forward(inputs, reset=(initial_state is None))
        return X[warmup:], inputs[warmup:]

    def fit_readout(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Union[np.ndarray, torch.Tensor],
        washout: int = 100,
        reg: float = 1e-4,
        warmup: Optional[int] = None,
        ridge_alpha: Optional[float] = None,
    ) -> "MultiHeadPrimePhaseReservoir":
        """
        Fit readout weights using closed-form Ridge Regression (Tikhonov Regularization):
        W_out = Y^T Z (Z^T Z + reg * I)^{-1}
        """
        wash = warmup if warmup is not None else washout
        regularization = ridge_alpha if ridge_alpha is not None else reg

        if not isinstance(U, torch.Tensor):
            U_t = torch.tensor(U, dtype=self.dtype, device=self.device)
        else:
            U_t = U.to(dtype=self.dtype, device=self.device)
        if U_t.ndim == 1:
            U_t = U_t.unsqueeze(1)

        if not isinstance(Y, torch.Tensor):
            Y_t = torch.tensor(Y, dtype=self.dtype, device=self.device)
        else:
            Y_t = Y.to(dtype=self.dtype, device=self.device)
        if Y_t.ndim == 1:
            Y_t = Y_t.unsqueeze(1)

        # Normalization statistics
        if self.normalize_inputs:
            self.u_mean = U_t.mean(dim=0)
            self.u_std = U_t.std(dim=0)
            self.u_std[self.u_std < 1e-6] = 1.0

        self.is_fitted = True

        # Forward pass
        _, Z = self.forward(U_t, reset=True)

        Z_train = Z[wash:]
        Y_train = Y_t[wash:]

        # Solve Ridge: (Z^T Z + reg * I) W_out^T = Z^T Y
        D = Z_train.shape[1]
        ZT_Z = Z_train.T @ Z_train
        # Adaptive regularization floor ensuring numerical conditioning across seeds
        reg_floor = 1e-4 * (torch.trace(ZT_Z) / float(D)).clamp(min=1e-6)
        effective_reg = max(float(regularization), float(reg_floor.item()))
        reg_eye = effective_reg * torch.eye(D, dtype=self.dtype, device=self.device)
        ZT_Y = Z_train.T @ Y_train

        # W_out is (n_outputs, readout_dim)
        W_out_T = torch.linalg.solve(ZT_Z + reg_eye, ZT_Y)
        self.W_out = W_out_T.T

        return self

    def predict(
        self,
        U: Union[np.ndarray, torch.Tensor],
        reset: bool = False,
    ) -> np.ndarray:
        """
        Teacher-forced open-loop prediction. Returns predictions as numpy array.
        """
        if not self.is_fitted:
            raise RuntimeError("Model readout is not fitted. Call fit_readout first.")
        _, Z = self.forward(U, reset=reset)
        Y_pred = Z @ self.W_out.T
        return Y_pred.detach().cpu().numpy()

    def closed_loop_rollout(
        self,
        initial_input: Union[np.ndarray, torch.Tensor],
        steps: int,
        warmup_inputs: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> np.ndarray:
        """
        Autonomous recursive closed-loop forecasting:
        1. Drive reservoir with warmup_inputs to establish internal state.
        2. Recursively feed back prediction y_hat(t) as u(t+1) for steps.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before running closed_loop_rollout")

        self.reset_state()
        if warmup_inputs is not None:
            self.forward(warmup_inputs, reset=True)
            u_prev_init = warmup_inputs[-1]
        else:
            u_prev_init = initial_input

        current_u = initial_input
        if not isinstance(current_u, torch.Tensor):
            current_u = torch.tensor(current_u, dtype=self.dtype, device=self.device)
        else:
            current_u = current_u.to(dtype=self.dtype, device=self.device)
        if current_u.ndim == 1:
            current_u = current_u.unsqueeze(0)

        u_prev = u_prev_init
        if not isinstance(u_prev, torch.Tensor):
            u_prev = torch.tensor(u_prev, dtype=self.dtype, device=self.device)
        else:
            u_prev = u_prev.to(dtype=self.dtype, device=self.device)
        if u_prev.ndim == 1:
            u_prev = u_prev.unsqueeze(0)

        rollout = []
        for _ in range(steps):
            x_t = self.step(current_u)
            ones = torch.ones((1, 1), dtype=self.dtype, device=self.device)
            if not self.quadratic_features:
                z = torch.cat([ones, current_u, x_t], dim=1)
            else:
                z = torch.cat([ones, current_u, u_prev, x_t, x_t**2], dim=1)

            y_pred = z @ self.W_out.T
            rollout.append(y_pred.detach().cpu().numpy())
            u_prev = current_u
            current_u = y_pred

        return np.concatenate(rollout, axis=0)
