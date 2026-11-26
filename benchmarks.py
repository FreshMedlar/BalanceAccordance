"""
benchmarks.py
-------------
Standard benchmark suite and Baseline Echo State Network (ESN) implementation
for Reservoir Computing evaluations.

Reference implementations from ~/Projects/screening/reservoir/data.py and metrics.py.
Tasks:
1. Linear Memory Capacity (MC) (Jaeger 2002)
2. NARMA10 and NARMA30 (Nonlinear Auto-Regressive Moving Average)
3. Chaotic time-series prediction:
   - Mackey-Glass delayed differential equation
   - Lorenz-63 3D chaotic attractor

Includes:
- BaselineESN: standard fixed random recurrent reservoir with ridge regression readout.
- Standard evaluation routines: evaluate_mc, evaluate_narma, evaluate_mackey_glass, evaluate_lorenz.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import torch
import torch.nn as nn


# =====================================================================
# 1. Benchmark Data Generators
# =====================================================================

def generate_memory_capacity(
    length: int = 5000,
    max_delay: int = 100,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate dataset for the Information Memory Capacity (MC) task (Jaeger 2002).

    Input: u(t) ~ Uniform[-1, 1]
    Target at delay d: y_d(t) = u(t - d) for d = 1 ... max_delay.
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1.0, 1.0, size=length)
    Y = np.zeros((length, max_delay), dtype=np.float64)

    for d in range(1, max_delay + 1):
        Y[d:, d - 1] = u[:-d]

    return u.reshape(-1, 1), Y


def generate_narma(
    k: int = 10,
    length: int = 5000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate NARMA-k (Nonlinear Auto-Regressive Moving Average) time series.

    General formula:
        y(t+1) = alpha * y(t) + beta * y(t) * sum_{i=0}^{k-1} y(t-i)
                 + gamma * u(t - (k-1)) * u(t) + delta

    Input u(t) drawn from Uniform[0, 0.5].
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 0.5, size=length)
    y = np.zeros(length, dtype=np.float64)

    # Standard benchmark coefficients
    if k == 10:
        alpha, beta, gamma, delta = 0.3, 0.05, 1.5, 0.1
    elif k == 20:
        alpha, beta, gamma, delta = 0.3, 0.025, 1.5, 0.1
    elif k == 30:
        alpha, beta, gamma, delta = 0.2, 0.04, 1.5, 0.001
    else:
        alpha, beta, gamma, delta = 0.3, 0.05 * (10.0 / k), 1.5, 0.1

    # Simulate recurrence
    for t in range(k, length - 1):
        y_sum = np.sum(y[t - k + 1 : t + 1])
        y[t + 1] = alpha * y[t] + beta * y[t] * y_sum + gamma * u[t - k + 1] * u[t] + delta

    return u.reshape(-1, 1), y.reshape(-1, 1)


def generate_mackey_glass(
    length: int = 5000,
    tau: float = 17.0,
    dt: float = 0.1,
    sample_stride: int = 10,
    beta: float = 0.2,
    gamma: float = 0.1,
    n: float = 10.0,
    warmup: int = 2000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate Mackey-Glass chaotic time series using Runge-Kutta 4th order (RK4) integration.

    Differential equation with delay:
        dx/dt = beta * x(t - tau) / (1 + x(t - tau)^n) - gamma * x(t)
    """
    rng = np.random.default_rng(seed)

    delay_steps = int(round(tau / dt))
    if delay_steps < 1:
        delay_steps = 1

    total_sampled_steps = length + warmup + 1
    total_integration_steps = total_sampled_steps * sample_stride

    # Initial history buffer: values around 1.1 with small perturbation
    history_len = delay_steps + 1
    history = 1.1 + 0.1 * (rng.uniform(-1.0, 1.0, size=history_len))

    buffer = np.zeros(delay_steps, dtype=np.float64)
    buffer[:] = history[-delay_steps:]
    buf_idx = 0

    x_curr = float(history[-1])

    def mg_rhs(x_now: float, x_delayed: float) -> float:
        return (beta * x_delayed) / (1.0 + (x_delayed ** n)) - gamma * x_now

    sampled_values = np.empty(total_sampled_steps, dtype=np.float64)
    sampled_idx = 0

    for step in range(total_integration_steps):
        if step % sample_stride == 0 and sampled_idx < total_sampled_steps:
            sampled_values[sampled_idx] = x_curr
            sampled_idx += 1

        x_delayed = buffer[buf_idx]

        # RK4 step
        k1 = mg_rhs(x_curr, x_delayed)
        k2 = mg_rhs(x_curr + 0.5 * dt * k1, x_delayed)
        k3 = mg_rhs(x_curr + 0.5 * dt * k2, x_delayed)
        k4 = mg_rhs(x_curr + dt * k3, x_delayed)

        x_next = x_curr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        buffer[buf_idx] = x_curr
        buf_idx = (buf_idx + 1) % delay_steps
        x_curr = x_next

    # Discard warmup
    valid_series = sampled_values[warmup:]
    u = valid_series[:-1].reshape(-1, 1)
    y = valid_series[1:].reshape(-1, 1)
    return u[:length], y[:length]


def generate_lorenz(
    length: int = 5000,
    dt: float = 0.01,
    sample_stride: int = 5,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
    warmup: int = 2000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate Lorenz-63 3D chaotic attractor using RK4 integration.

    dx/dt = sigma * (y - x)
    dy/dt = x * (rho - z) - y
    dz/dt = x * y - beta * z
    """
    rng = np.random.default_rng(seed)
    state = np.array([1.0, 1.0, 1.0], dtype=np.float64) + 0.1 * rng.uniform(-1.0, 1.0, 3)

    def lorenz_deriv(s: np.ndarray) -> np.ndarray:
        x, y, z = s[0], s[1], s[2]
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        return np.array([dx, dy, dz], dtype=np.float64)

    total_steps = (length + warmup + 1) * sample_stride
    trajectory = []

    for step in range(total_steps):
        if step % sample_stride == 0:
            trajectory.append(state.copy())

        k1 = lorenz_deriv(state)
        k2 = lorenz_deriv(state + 0.5 * dt * k1)
        k3 = lorenz_deriv(state + 0.5 * dt * k2)
        k4 = lorenz_deriv(state + dt * k3)
        state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    trajectory = np.array(trajectory, dtype=np.float64)[warmup:]
    u = trajectory[:-1]
    y = trajectory[1:]
    return u[:length], y[:length]


# =====================================================================
# 2. Evaluation Metrics
# =====================================================================

def compute_nrmse(y_true: Union[np.ndarray, torch.Tensor], y_pred: Union[np.ndarray, torch.Tensor]) -> float:
    """Normalized Root Mean Squared Error."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        return float("inf")

    mse = float(np.mean((y_true - y_pred) ** 2))
    var = float(np.var(y_true))
    if var < 1e-12:
        return float(np.sqrt(mse))
    return float(np.sqrt(mse / var))


def compute_nmse(y_true: Union[np.ndarray, torch.Tensor], y_pred: Union[np.ndarray, torch.Tensor]) -> float:
    """Normalized Mean Squared Error."""
    nrmse = compute_nrmse(y_true, y_pred)
    if not np.isfinite(nrmse):
        return float("inf")
    return float(nrmse ** 2)


def compute_memory_capacity(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
) -> Tuple[float, List[float]]:
    """
    Compute Information Memory Capacity (MC) score:
    sum of squared Pearson correlation coefficients across delay horizons.
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")

    max_delay = y_true.shape[1]
    mc_profile: List[float] = []

    for d in range(max_delay):
        yt = y_true[:, d]
        yp = y_pred[:, d]

        if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
            mc_profile.append(0.0)
            continue

        cov_matrix = np.cov(yt, yp)
        var_t = cov_matrix[0, 0]
        var_p = cov_matrix[1, 1]
        cov_tp = cov_matrix[0, 1]

        if var_t > 1e-12 and var_p > 1e-12:
            r2 = float((cov_tp ** 2) / (var_t * var_p))
            r2 = max(0.0, min(1.0, r2))
            mc_profile.append(r2)
        else:
            mc_profile.append(0.0)

    total_mc = float(np.sum(mc_profile))
    return total_mc, mc_profile


def compute_vpt(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.4,
) -> int:
    """Valid Prediction Time (VPT): number of steps before normalized error exceeds threshold."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    T = len(y_true)
    std_t = np.std(y_true, axis=0)
    std_t[std_t < 1e-12] = 1.0

    err = np.abs(y_true - y_pred) / std_t
    max_err_per_step = np.max(err, axis=1)

    vpt = T
    for t in range(T):
        if not np.isfinite(max_err_per_step[t]) or max_err_per_step[t] > threshold:
            vpt = t
            break
    return vpt


def compute_attractor_divergence(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
) -> Dict[str, Union[bool, float]]:
    """Assess long-term attractor stability of autonomous rollouts."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if not np.all(np.isfinite(y_pred)):
        return {
            "is_diverged": True,
            "is_collapsed": False,
            "is_stable": False,
            "variance_ratio": 0.0,
            "mean_error": float("inf"),
        }

    span_true = float(np.ptp(y_true))
    span_pred = float(np.ptp(y_pred))
    var_true = float(np.var(y_true))
    var_pred = float(np.var(y_pred))

    is_diverged = bool(span_pred > 20.0 * (span_true + 1e-6))
    is_collapsed = bool(var_pred < 1e-4 * (var_true + 1e-6))
    is_stable = bool((not is_diverged) and (not is_collapsed))
    var_ratio = float(var_pred / (var_true + 1e-12))
    mean_err = float(np.abs(np.mean(y_true) - np.mean(y_pred)))

    return {
        "is_diverged": is_diverged,
        "is_collapsed": is_collapsed,
        "is_stable": is_stable,
        "variance_ratio": var_ratio,
        "mean_error": mean_err,
    }


# =====================================================================
# 3. Baseline ESN (Classic Fixed Random Recurrent Reservoir)
# =====================================================================

class BaselineESN:
    """
    Standard Baseline Echo State Network (ESN) with leaky-integrator recurrent neurons
    and Ridge Regression linear readout. Fully PyTorch tensorized for consistency.
    """

    def __init__(
        self,
        n_inputs: int = 1,
        n_reservoir: int = 300,
        n_outputs: int = 1,
        spectral_radius: float = 0.95,
        leaking_rate: float = 0.8,
        input_scaling: float = 0.5,
        bias_scaling: float = 0.1,
        density: float = 0.1,
        include_input: bool = True,
        include_bias: bool = True,
        quadratic_features: bool = False,
        orthogonal_reservoir: bool = False,
        seed: int = 42,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.n_inputs = n_inputs
        self.n_reservoir = n_reservoir
        self.n_outputs = n_outputs
        self.spectral_radius = spectral_radius
        self.leaking_rate = leaking_rate
        self.input_scaling = input_scaling
        self.bias_scaling = bias_scaling
        self.density = density
        self.include_input = include_input
        self.include_bias = include_bias
        self.quadratic_features = quadratic_features
        self.orthogonal_reservoir = orthogonal_reservoir
        self.seed = seed
        self.device = torch.device(device)
        self.dtype = dtype

        # Feature dimension
        self.d_features = self.n_reservoir
        if self.quadratic_features:
            self.d_features += self.n_reservoir
        if self.include_input:
            self.d_features += self.n_inputs
        if self.include_bias:
            self.d_features += 1

        self.W_out: Optional[torch.Tensor] = None  # (n_outputs, d_features)
        self.current_state = torch.zeros(self.n_reservoir, dtype=self.dtype, device=self.device)

        self._init_weights()

    def _init_weights(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        # 1. Input weights
        self.W_in = (torch.rand(self.n_reservoir, self.n_inputs, generator=gen, dtype=self.dtype) * 2.0 - 1.0) * self.input_scaling
        self.W_in = self.W_in.to(self.device)

        # 2. Bias
        self.b = (torch.rand(self.n_reservoir, generator=gen, dtype=self.dtype) * 2.0 - 1.0) * self.bias_scaling
        self.b = self.b.to(self.device)

        # 3. Recurrent reservoir weights
        if self.orthogonal_reservoir:
            # Haar-distributed random orthogonal matrix via QR decomposition (Clark 2026)
            H = torch.randn(self.n_reservoir, self.n_reservoir, generator=gen, dtype=self.dtype)
            Q, R = torch.linalg.qr(H)
            d = torch.diagonal(R)
            ph = d.sign()
            ph[ph == 0] = 1.0
            Q = Q * ph.unsqueeze(0)
            self.W = (Q * self.spectral_radius).to(self.device)
        else:
            W_raw = (torch.rand(self.n_reservoir, self.n_reservoir, generator=gen, dtype=self.dtype) * 2.0 - 1.0)
            mask = (torch.rand(self.n_reservoir, self.n_reservoir, generator=gen) < self.density).to(self.dtype)
            W_sparse = W_raw * mask

            # Scale spectral radius
            eigvals = torch.linalg.eigvals(W_sparse.cpu())
            current_sr = torch.max(torch.abs(eigvals)).real.item()
            if current_sr > 1e-7:
                W_sparse = W_sparse * (self.spectral_radius / current_sr)
            self.W = W_sparse.to(self.device)

    def reset_state(self) -> None:
        self.current_state = torch.zeros(self.n_reservoir, dtype=self.dtype, device=self.device)

    def _build_features(self, u_t: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """Construct feature vector [1.0, u(t), x(t), (optional x(t)^2)]."""
        parts = []
        if self.include_bias:
            parts.append(torch.ones(1, dtype=self.dtype, device=self.device))
        if self.include_input:
            parts.append(u_t)
        parts.append(x_t)
        if self.quadratic_features:
            parts.append(x_t ** 2)
        return torch.cat(parts, dim=0)

    def step(self, u_t: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """One step update."""
        if not isinstance(u_t, torch.Tensor):
            u_t = torch.tensor(u_t, dtype=self.dtype, device=self.device)
        else:
            u_t = u_t.to(dtype=self.dtype, device=self.device)
        if u_t.ndim == 0:
            u_t = u_t.unsqueeze(0)

        pre = torch.matmul(self.W_in, u_t) + torch.matmul(self.W, self.current_state) + self.b
        x_tilde = torch.tanh(pre)
        self.current_state = (1.0 - self.leaking_rate) * self.current_state + self.leaking_rate * x_tilde
        return self.current_state

    def forward(
        self,
        U: Union[np.ndarray, torch.Tensor],
        reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
        Z = torch.empty((T, self.d_features), dtype=self.dtype, device=self.device)

        for t in range(T):
            u_t = U[t]
            x_t = self.step(u_t)
            X[t] = x_t
            Z[t] = self._build_features(u_t, x_t)

        return X, Z

    def fit_readout(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Union[np.ndarray, torch.Tensor],
        washout: int = 100,
        reg: float = 1e-4,
    ) -> "BaselineESN":
        if not isinstance(Y, torch.Tensor):
            Y = torch.tensor(Y, dtype=self.dtype, device=self.device)
        else:
            Y = Y.to(dtype=self.dtype, device=self.device)
        if Y.ndim == 1:
            Y = Y.unsqueeze(1)

        T = Y.shape[0]
        if T <= washout:
            raise ValueError(f"Sequence length {T} must exceed washout {washout}")

        _, Z = self.forward(U, reset=True)

        Z_train = Z[washout:]
        Y_train = Y[washout:]

        d = self.d_features
        ZT = Z_train.t()
        ZTZ = torch.matmul(ZT, Z_train)
        ZTY = torch.matmul(ZT, Y_train)

        reg_eye = reg * torch.eye(d, dtype=self.dtype, device=self.device)
        A = ZTZ + reg_eye

        W_out_t = torch.linalg.solve(A, ZTY)
        self.W_out = W_out_t.t()
        return self

    def predict(
        self,
        U: Union[np.ndarray, torch.Tensor],
        reset: bool = False,
    ) -> np.ndarray:
        if self.W_out is None:
            raise RuntimeError("Model readout is not fitted. Call fit_readout first.")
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
            x_t = self.step(current_u)
            z_t = self._build_features(current_u, x_t)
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
        """Compute evaluation metrics on sequence."""
        if not isinstance(Y, torch.Tensor):
            Y_np = np.asarray(Y, dtype=np.float64)
        else:
            Y_np = Y.detach().cpu().numpy()
        if Y_np.ndim == 1:
            Y_np = Y_np.reshape(-1, 1)

        Y_pred = self.predict(U, reset=False)
        y_true_valid = Y_np[washout:]
        y_pred_valid = Y_pred[washout:]

        nrmse = compute_nrmse(y_true_valid, y_pred_valid)
        nmse = compute_nmse(y_true_valid, y_pred_valid)
        return {"nrmse": nrmse, "nmse": nmse}


# =====================================================================
# 4. Standard Benchmark Evaluation Routines
# =====================================================================

def evaluate_memory_capacity_benchmark(
    model_factory,
    reservoir_size: int = 300,
    max_delay: int = 80,
    data_len: int = 5000,
    train_ratio: float = 0.7,
    washout: int = 200,
    reg: float = 1e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate a model on the Linear Memory Capacity benchmark.
    model_factory: callable (n_inputs, n_reservoir, n_outputs, ...) -> model
    """
    u, Y = generate_memory_capacity(length=data_len, max_delay=max_delay, seed=seed)
    split = int(train_ratio * data_len)
    u_tr, Y_tr = u[:split], Y[:split]
    u_te, Y_te = u[split:], Y[split:]

    model = model_factory(
        n_inputs=1,
        n_reservoir=reservoir_size,
        n_outputs=max_delay,
        spectral_radius=0.98,
        leaking_rate=1.0,
        input_scaling=0.1,
        seed=seed,
    )
    model.fit_readout(u_tr, Y_tr, washout=washout, reg=reg)

    Y_pred = model.predict(u_te, reset=False)
    test_wash = 100
    mc_score, mc_profile = compute_memory_capacity(Y_te[test_wash:], Y_pred[test_wash:])

    return {
        "mc_score": mc_score,
        "mc_profile": mc_profile,
        "max_delay": max_delay,
        "reservoir_size": reservoir_size,
        "mc_ratio": mc_score / reservoir_size,
    }


def evaluate_narma_benchmark(
    model_factory,
    k: int = 10,
    reservoir_size: int = 300,
    data_len: int = 5000,
    train_ratio: float = 0.7,
    washout: int = 200,
    reg: float = 1e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate a model on NARMA-k (e.g. k=10 or k=30).
    model_factory: callable (n_inputs, n_reservoir, n_outputs, ...) -> model
    """
    u, y = generate_narma(k=k, length=data_len, seed=seed)
    split = int(train_ratio * data_len)
    u_tr, y_tr = u[:split], y[:split]
    u_te, y_te = u[split:], y[split:]

    leaking_rate = 0.8 if k <= 20 else 0.6
    spectral_radius = 0.95 if k <= 20 else 0.98

    model = model_factory(
        n_inputs=1,
        n_reservoir=reservoir_size,
        n_outputs=1,
        spectral_radius=spectral_radius,
        leaking_rate=leaking_rate,
        input_scaling=0.2,
        seed=seed,
    )
    model.fit_readout(u_tr, y_tr, washout=washout, reg=reg)

    y_pred = model.predict(u_te, reset=False)
    test_wash = 100
    nrmse = compute_nrmse(y_te[test_wash:], y_pred[test_wash:])
    nmse = compute_nmse(y_te[test_wash:], y_pred[test_wash:])

    return {
        "k": k,
        "nrmse": nrmse,
        "nmse": nmse,
        "y_true": y_te[test_wash:],
        "y_pred": y_pred[test_wash:],
    }


def evaluate_mackey_glass_benchmark(
    model_factory,
    reservoir_size: int = 300,
    data_len: int = 5000,
    tau: float = 17.0,
    train_ratio: float = 0.6,
    washout: int = 200,
    reg: float = 1e-5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate a model on Mackey-Glass 1-step ahead prediction.
    model_factory: callable (n_inputs, n_reservoir, n_outputs, ...) -> model
    """
    u, y = generate_mackey_glass(length=data_len, tau=tau, seed=seed)
    split = int(train_ratio * data_len)
    u_tr, y_tr = u[:split], y[:split]
    u_te, y_te = u[split:], y[split:]

    model = model_factory(
        n_inputs=1,
        n_reservoir=reservoir_size,
        n_outputs=1,
        spectral_radius=0.95,
        leaking_rate=0.8,
        input_scaling=0.5,
        seed=seed,
        dtype=torch.float64,
    )
    model.fit_readout(u_tr, y_tr, washout=washout, reg=reg)

    # 1. Open-loop 1-step prediction
    y_pred = model.predict(u_te, reset=False)
    test_wash = 100
    nrmse = compute_nrmse(y_te[test_wash:], y_pred[test_wash:])
    nmse = compute_nmse(y_te[test_wash:], y_pred[test_wash:])

    # 2. Closed-loop autonomous rollout
    rollout_len = 400
    warmup_len = 200
    warmup_u = u_te[:warmup_len]
    initial_u = y_te[warmup_len - 1]
    gt_continuation = y_te[warmup_len : warmup_len + rollout_len]

    rollout_pred = model.closed_loop_rollout(
        initial_input=initial_u,
        steps=len(gt_continuation),
        warmup_inputs=warmup_u,
    )
    auto_vpt = compute_vpt(gt_continuation, rollout_pred, threshold=0.4)
    auto_nrmse = compute_nrmse(gt_continuation, rollout_pred)
    diag = compute_attractor_divergence(gt_continuation, rollout_pred)

    return {
        "nrmse": nrmse,
        "nmse": nmse,
        "autonomous_vpt": auto_vpt,
        "autonomous_nrmse": auto_nrmse,
        "attractor_stability": diag,
        "y_true": y_te[test_wash:],
        "y_pred": y_pred[test_wash:],
    }


def evaluate_lorenz_benchmark(
    model_factory,
    reservoir_size: int = 300,
    data_len: int = 5000,
    train_ratio: float = 0.6,
    washout: int = 200,
    reg: float = 1e-5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate a model on Lorenz-63 3D chaotic attractor prediction.
    model_factory: callable (n_inputs, n_reservoir, n_outputs, ...) -> model
    """
    u, y = generate_lorenz(length=data_len, seed=seed)
    split = int(train_ratio * data_len)
    u_tr, y_tr = u[:split], y[:split]
    u_te, y_te = u[split:], y[split:]

    model = model_factory(
        n_inputs=3,
        n_reservoir=reservoir_size,
        n_outputs=3,
        spectral_radius=0.90,
        leaking_rate=0.5,
        input_scaling=0.3,
        seed=seed,
        dtype=torch.float64,
    )
    model.fit_readout(u_tr, y_tr, washout=washout, reg=reg)

    y_pred = model.predict(u_te, reset=False)
    test_wash = 100
    nrmse = compute_nrmse(y_te[test_wash:], y_pred[test_wash:])
    nmse = compute_nmse(y_te[test_wash:], y_pred[test_wash:])

    # Autonomous rollout
    rollout_len = 400
    warmup_len = 200
    warmup_u = u_te[:warmup_len]
    initial_u = y_te[warmup_len - 1]
    gt_continuation = y_te[warmup_len : warmup_len + rollout_len]

    rollout_pred = model.closed_loop_rollout(
        initial_input=initial_u,
        steps=len(gt_continuation),
        warmup_inputs=warmup_u,
    )
    auto_vpt = compute_vpt(gt_continuation, rollout_pred, threshold=0.4)
    auto_nrmse = compute_nrmse(gt_continuation, rollout_pred)
    diag = compute_attractor_divergence(gt_continuation, rollout_pred)

    return {
        "nrmse": nrmse,
        "nmse": nmse,
        "autonomous_vpt": auto_vpt,
        "autonomous_nrmse": auto_nrmse,
        "attractor_stability": diag,
        "y_true": y_te[test_wash:],
        "y_pred": y_pred[test_wash:],
    }
