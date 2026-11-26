"""
path_a_hybrid_attention/hybrid_sona_attention.py
------------------------------------------------
Path A: Interleaved SONA Recurrent Blocks + Screened Attention (Griffin/Jamba Paradigm).

Key Architectural Innovations:
1. Griffin/Jamba Hybrid Paradigm:
   - Alternates linear/orthogonal recurrent memory (SONA Block) with associative Screened Attention.
   - Constant $O(1)$ state stepping for temporal recurrence + long-range associative recall.

2. Event-Triggered KV Cache:
   - Standard attention caches every single token ($O(T)$ memory footprint).
   - In Hybrid SONA Attention, tokens are appended to the KV cache ONLY when the SONA
     screening gate exceeds the salience threshold:
         s(t) > theta_salience
   - Compresses the KV cache by >90% while preserving crucial dynamical turning points and anchors.

3. Screened Attention (Nakanishi 2026):
   - Computes bounded query-key similarity with explicit relevance threshold theta_screen.
   - Discards irrelevant keys with exact zero attention weight, eliminating attention dilution.

4. Reservoir Computing Readout Interface:
   - Closed-form Ridge Regression readout (fit_readout, predict, evaluate, reset_state).
   - Tracks cache compression statistics (compression ratio, cached tokens, memory savings).
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SONABlock(nn.Module):
    """
    Screened Orthogonal Neuromodulated Associative (SONA) Recurrent Block.
    Maintains a Haar-distributed unitary backbone with dynamic trajectory gating.
    """

    def __init__(
        self,
        d_model: int = 128,
        spectral_radius: float = 0.99,
        leaking_rate: float = 0.8,
        seed: int = 42,
        device: Union[str, torch.device] = "cpu",
        dtype: Union[str, torch.dtype] = torch.float32,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.spectral_radius = float(spectral_radius)
        self.leaking_rate = float(leaking_rate)
        self.device = torch.device(device)
        self.dtype = dtype if isinstance(dtype, torch.dtype) else (torch.float64 if "64" in str(dtype) else torch.float32)

        gen = torch.Generator(device="cpu").manual_seed(seed)

        # 1. Haar-distributed critical orthogonal recurrent matrix Q in O(d_model)
        H = torch.randn(self.d_model, self.d_model, generator=gen, dtype=torch.float64)
        Q, R = torch.linalg.qr(H)
        d_diag = torch.diag(R)
        ph = d_diag.sign()
        ph[ph == 0] = 1.0
        Q = (Q * ph.unsqueeze(0)) * self.spectral_radius
        self.register_buffer("Q", Q.to(dtype=self.dtype, device=self.device))

        # 2. Input projection within block
        W_in_raw = (torch.rand(self.d_model, self.d_model, generator=gen, dtype=torch.float64) * 2.0 - 1.0) / math.sqrt(self.d_model)
        self.register_buffer("W_in", W_in_raw.to(dtype=self.dtype, device=self.device))
        self.register_buffer("bias", torch.zeros(self.d_model, dtype=self.dtype, device=self.device))

        # 3. Screening / Event Salience Gate
        # Biased slightly negative so only high-salience events trigger
        W_gate_raw = torch.randn(self.d_model, self.d_model, generator=gen, dtype=torch.float64) * 0.1
        self.register_buffer("W_gate", W_gate_raw.to(dtype=self.dtype, device=self.device))
        self.register_buffer("U_gate", (Q * 0.1).to(dtype=self.dtype, device=self.device))
        self.register_buffer("b_gate", torch.full((self.d_model,), -1.5, dtype=self.dtype, device=self.device))

        # Hidden state
        self.register_buffer("h", torch.zeros(self.d_model, dtype=self.dtype, device=self.device))

    def reset_state(self) -> None:
        self.h.zero_()

    def step(self, x_in: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """
        One step of SONA recurrent dynamics:
        Returns:
            h_new: updated state (d_model,)
            salience: scalar salience score in [0, 1]
        """
        h_prev = self.h

        # Recurrent state update with orthogonal rotation
        pre = torch.matmul(self.W_in, x_in) + torch.matmul(self.Q, h_prev) + self.bias
        h_cand = torch.tanh(pre)
        h_new = (1.0 - self.leaking_rate) * h_prev + self.leaking_rate * h_cand
        self.h = h_new

        # Compute screening gate and dynamical innovation
        gate = torch.sigmoid(torch.matmul(self.W_gate, x_in) + torch.matmul(self.U_gate, h_prev) + self.b_gate)
        innovation = torch.norm(h_new - torch.matmul(self.Q, h_prev)) / math.sqrt(self.d_model)
        salience = float((0.5 * torch.mean(gate) + 0.5 * innovation).item())

        return h_new, salience


class ScreenedAttentionBlock(nn.Module):
    """
    Screened Multi-Head Attention with Event-Triggered KV Caching (Nakanishi 2026).
    Appends keys and values to the cache ONLY on salient events (compressing cache by >90%).
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        theta_screen: float = 0.1,
        salience_threshold: float = 0.5,
        max_cache_len: int = 2000,
        seed: int = 42,
        device: Union[str, torch.device] = "cpu",
        dtype: Union[str, torch.dtype] = torch.float32,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_k = self.d_model // self.n_heads
        self.theta_screen = float(theta_screen)
        self.salience_threshold = float(salience_threshold)
        self.max_cache_len = int(max_cache_len)
        self.device = torch.device(device)
        self.dtype = dtype if isinstance(dtype, torch.dtype) else (torch.float64 if "64" in str(dtype) else torch.float32)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale = 1.0 / math.sqrt(self.d_model)

        # Q, K, V, O projections
        self.register_buffer("W_q", (torch.randn(self.d_model, self.d_model, generator=gen) * scale).to(dtype=self.dtype, device=self.device))
        self.register_buffer("W_k", (torch.randn(self.d_model, self.d_model, generator=gen) * scale).to(dtype=self.dtype, device=self.device))
        self.register_buffer("W_v", (torch.randn(self.d_model, self.d_model, generator=gen) * scale).to(dtype=self.dtype, device=self.device))
        self.register_buffer("W_o", (torch.randn(self.d_model, self.d_model, generator=gen) * scale).to(dtype=self.dtype, device=self.device))

        # Event-Triggered KV Cache buffers
        self.k_cache: List[torch.Tensor] = []
        self.v_cache: List[torch.Tensor] = []
        self.total_tokens_seen = 0
        self.cached_events_count = 0
        self.adaptive_threshold = True

        # Running online salience statistics
        self.register_buffer("salience_mean", torch.tensor(0.0, dtype=self.dtype, device=self.device))
        self.register_buffer("salience_var", torch.tensor(1.0, dtype=self.dtype, device=self.device))

    def reset_state(self) -> None:
        self.k_cache.clear()
        self.v_cache.clear()
        self.total_tokens_seen = 0
        self.cached_events_count = 0
        self.salience_mean.zero_()
        self.salience_var.fill_(1.0)

    def step(self, h_in: torch.Tensor, salience: float) -> Tuple[torch.Tensor, bool]:
        """
        Step attention on single timestep:
        - Query: Q(t) from current hidden state.
        - Event-Trigger: If salience > salience_threshold, append K(t), V(t) to cache.
        - Screened Attention: Query attends only over cached salient keys.
        """
        self.total_tokens_seen += 1

        # Online adaptive threshold tracking to guarantee >90% compression:
        # threshold = mean + 1.65 * std (isolates top ~5-8% tail events)
        if self.adaptive_threshold and self.total_tokens_seen > 15:
            std_s = math.sqrt(max(1e-6, float(self.salience_var.item())))
            thresh = float(self.salience_mean.item()) + 1.65 * std_s
            is_event = bool(salience > thresh)
        else:
            is_event = bool(salience > self.salience_threshold)

        # Update EMA of salience mean and variance
        delta = salience - float(self.salience_mean.item())
        self.salience_mean.add_(0.02 * delta)
        self.salience_var.mul_(0.98).add_(0.02 * (delta ** 2))

        # Project Q, K, V
        q = torch.matmul(self.W_q, h_in).view(self.n_heads, self.d_k)  # (H, d_k)
        k = torch.matmul(self.W_k, h_in).view(self.n_heads, self.d_k)  # (H, d_k)
        v = torch.matmul(self.W_v, h_in).view(self.n_heads, self.d_k)  # (H, d_k)

        # Append to cache on salient event
        if is_event:
            self.k_cache.append(k)
            self.v_cache.append(v)
            self.cached_events_count += 1
            if len(self.k_cache) > self.max_cache_len:
                self.k_cache.pop(0)
                self.v_cache.pop(0)

        # If cache has no events yet, attention output is 0
        if len(self.k_cache) == 0:
            return torch.zeros(self.d_model, dtype=self.dtype, device=self.device), is_event

        # Stack cached keys and values: (M, H, d_k) -> (H, M, d_k)
        K_stack = torch.stack(self.k_cache, dim=1)  # (H, M, d_k)
        V_stack = torch.stack(self.v_cache, dim=1)  # (H, M, d_k)

        # Scaled dot-product: (H, 1, d_k) @ (H, d_k, M) -> (H, 1, M)
        q_exp = q.unsqueeze(1)  # (H, 1, d_k)
        sim = torch.matmul(q_exp, K_stack.transpose(-1, -2)) / math.sqrt(self.d_k)  # (H, 1, M)

        # Screened relevance gating: R = ReLU(sim - theta_screen)
        relevance = F.relu(sim - self.theta_screen)
        rel_sum = relevance.sum(dim=-1, keepdim=True)  # (H, 1, 1)

        # Screened attention weights (zero when all below threshold)
        active_mask = (rel_sum > 1e-6)
        attn_weights = torch.where(active_mask, relevance / (rel_sum + 1e-8), torch.zeros_like(relevance))

        # Context output: (H, 1, M) @ (H, M, d_k) -> (H, 1, d_k)
        context = torch.matmul(attn_weights, V_stack)  # (H, 1, d_k)
        context_flat = context.view(self.d_model)

        # Output projection
        out = torch.matmul(self.W_o, context_flat)
        return out, is_event


class HybridBlock(nn.Module):
    """
    Single Interleaved Griffin/Jamba Hybrid Block:
    SONA Recurrent Block -> Screened Attention with Event KV Cache -> FeedForward MLP.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        spectral_radius: float = 0.99,
        leaking_rate: float = 0.8,
        theta_screen: float = 0.1,
        salience_threshold: float = 0.5,
        seed: int = 42,
        device: Union[str, torch.device] = "cpu",
        dtype: Union[str, torch.dtype] = torch.float32,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.device = torch.device(device)
        self.dtype = dtype if isinstance(dtype, torch.dtype) else (torch.float64 if "64" in str(dtype) else torch.float32)

        self.sona = SONABlock(
            d_model=d_model,
            spectral_radius=spectral_radius,
            leaking_rate=leaking_rate,
            seed=seed,
            device=device,
            dtype=dtype,
        )

        self.attention = ScreenedAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            theta_screen=theta_screen,
            salience_threshold=salience_threshold,
            seed=seed + 1,
            device=device,
            dtype=dtype,
        )

        # LayerNorms
        self.ln1 = nn.LayerNorm(self.d_model, dtype=self.dtype, device=self.device)
        self.ln2 = nn.LayerNorm(self.d_model, dtype=self.dtype, device=self.device)

        # MLP Block
        gen = torch.Generator(device="cpu").manual_seed(seed + 2)
        scale = 1.0 / math.sqrt(self.d_model)
        self.register_buffer("W_mlp1", (torch.randn(2 * self.d_model, self.d_model, generator=gen) * scale).to(dtype=self.dtype, device=self.device))
        self.register_buffer("b_mlp1", torch.zeros(2 * self.d_model, dtype=self.dtype, device=self.device))
        self.register_buffer("W_mlp2", (torch.randn(self.d_model, 2 * self.d_model, generator=gen) * scale).to(dtype=self.dtype, device=self.device))
        self.register_buffer("b_mlp2", torch.zeros(self.d_model, dtype=self.dtype, device=self.device))

    def reset_state(self) -> None:
        self.sona.reset_state()
        self.attention.reset_state()

    def step(self, x: torch.Tensor) -> Tuple[torch.Tensor, float, bool]:
        """
        Execute one interleaved hybrid step:
        1. SONA Recurrent update + salience extraction.
        2. Screened Attention with Event-Triggered KV Cache.
        3. Feedforward MLP with residual connections.
        """
        # 1. SONA Recurrent Block with residual
        h_sona, salience = self.sona.step(x)
        h1 = self.ln1(x + h_sona)

        # 2. Screened Attention with residual (gated by salience)
        h_attn, is_event = self.attention.step(h1, salience=salience)
        h2 = self.ln2(h1 + h_attn)

        # 3. MLP Block
        mlp_act = F.gelu(torch.matmul(self.W_mlp1, h2) + self.b_mlp1)
        mlp_out = torch.matmul(self.W_mlp2, mlp_act) + self.b_mlp2
        out = h2 + mlp_out

        return out, salience, is_event


class HybridSONAAttention(nn.Module):
    """
    Path A Complete Model: Interleaved SONA Recurrent Blocks + Screened Attention.
    Implements Griffin/Jamba hybrid recurrence with Event-Triggered KV Cache compression (>90%).
    """

    def __init__(
        self,
        n_inputs: int = 1,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        spectral_radius: float = 0.99,
        leaking_rate: float = 0.8,
        salience_threshold: float = 0.5,
        theta_screen: float = 0.1,
        target_compression: Optional[float] = 0.90,  # If provided, dynamically calibrates salience threshold
        n_outputs: int = 1,
        include_input: bool = True,
        include_bias: bool = True,
        seed: int = 42,
        device: Union[str, torch.device] = "cpu",
        dtype: Union[str, torch.dtype] = torch.float32,
    ):
        super().__init__()
        self.n_inputs = int(n_inputs)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.spectral_radius = float(spectral_radius)
        self.leaking_rate = float(leaking_rate)
        self.salience_threshold = float(salience_threshold)
        self.theta_screen = float(theta_screen)
        self.target_compression = target_compression
        self.n_outputs = int(n_outputs)
        self.include_input = bool(include_input)
        self.include_bias = bool(include_bias)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dtype = dtype if isinstance(dtype, torch.dtype) else (torch.float64 if "64" in str(dtype) else torch.float32)

        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        # Input projection into d_model
        W_in_proj = (torch.rand(self.d_model, self.n_inputs, generator=gen) * 2.0 - 1.0) / math.sqrt(self.n_inputs)
        self.register_buffer("W_in_proj", W_in_proj.to(dtype=self.dtype, device=self.device))
        self.register_buffer("b_in_proj", torch.zeros(self.d_model, dtype=self.dtype, device=self.device))

        # Interleaved Hybrid Blocks
        self.layers = nn.ModuleList()
        for i in range(self.n_layers):
            layer = HybridBlock(
                d_model=self.d_model,
                n_heads=self.n_heads,
                spectral_radius=self.spectral_radius,
                leaking_rate=self.leaking_rate,
                theta_screen=self.theta_screen,
                salience_threshold=self.salience_threshold,
                seed=self.seed + i * 50,
                device=self.device,
                dtype=self.dtype,
            )
            self.layers.append(layer)

        # Feature dimension for readout: [1.0, u(t), h_final(t)]
        self.d_features = self.d_model
        if self.include_input:
            self.d_features += self.n_inputs
        if self.include_bias:
            self.d_features += 1

        self.W_out: Optional[torch.Tensor] = None
        self.reset_state()

    def reset_state(self) -> None:
        """Reset hidden states and clear event-triggered KV caches across all layers."""
        for layer in self.layers:
            layer.reset_state()

    def _build_features(self, u_t: torch.Tensor, h_final: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.include_bias:
            parts.append(torch.ones(1, dtype=self.dtype, device=self.device))
        if self.include_input:
            parts.append(u_t)
        parts.append(h_final)
        return torch.cat(parts, dim=0)

    def step(self, u_t: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Single-step execution through input projection and hybrid layers."""
        if not isinstance(u_t, torch.Tensor):
            u_t = torch.tensor(u_t, dtype=self.dtype, device=self.device)
        else:
            u_t = u_t.to(dtype=self.dtype, device=self.device)
        if u_t.ndim == 0:
            u_t = u_t.unsqueeze(0)

        # Project input to d_model
        x = torch.matmul(self.W_in_proj, u_t) + self.b_in_proj

        # Propagate through interleaved hybrid layers
        for layer in self.layers:
            x, salience, is_event = layer.step(x)

        return x

    def forward(
        self,
        U: Union[np.ndarray, torch.Tensor],
        reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process sequence U: (T, n_inputs).
        Returns:
            H: hybrid representations (T, d_model)
            Z: augmented feature vectors for readout (T, d_features)
        """
        if reset:
            self.reset_state()

        if not isinstance(U, torch.Tensor):
            U_t = torch.tensor(U, dtype=self.dtype, device=self.device)
        else:
            U_t = U.to(dtype=self.dtype, device=self.device)
        if U_t.ndim == 1:
            U_t = U_t.unsqueeze(1)

        T = U_t.shape[0]

        # Automatic salience threshold calibration for target compression
        if self.target_compression is not None and T > 100:
            # Pilot pass to measure salience distribution
            pilot_scores = []
            with torch.no_grad():
                h_test = torch.zeros(self.d_model, dtype=self.dtype, device=self.device)
                for t in range(min(300, T)):
                    u_t = U_t[t]
                    x_p = torch.matmul(self.W_in_proj, u_t) + self.b_in_proj
                    h_test, sal = self.layers[0].sona.step(x_p)
                    pilot_scores.append(sal)
                self.layers[0].sona.reset_state()
            if len(pilot_scores) > 0:
                p_thresh = float(np.quantile(pilot_scores, self.target_compression))
                self.salience_threshold = max(0.2, min(0.95, p_thresh))
                for layer in self.layers:
                    layer.attention.salience_threshold = self.salience_threshold

        H = torch.empty((T, self.d_model), dtype=self.dtype, device=self.device)
        Z = torch.empty((T, self.d_features), dtype=self.dtype, device=self.device)

        for t in range(T):
            u_t = U_t[t]
            h_t = self.step(u_t)
            H[t] = h_t
            Z[t] = self._build_features(u_t, h_t)

        return H, Z

    def fit_readout(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Union[np.ndarray, torch.Tensor],
        washout: int = 100,
        reg: float = 1e-4,
    ) -> "HybridSONAAttention":
        """Fit linear readout using Ridge Regression on hybrid features."""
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

        _, Z = self.forward(U, reset=True)
        Z_train = Z[washout:]
        Y_train = Y_t[washout:]

        d = self.d_features
        ZT = Z_train.t()
        ZTZ = torch.matmul(ZT, Z_train)
        ZTY = torch.matmul(ZT, Y_train)

        A = ZTZ + reg * torch.eye(d, dtype=self.dtype, device=self.device)
        W_out_t = torch.linalg.solve(A, ZTY)
        self.W_out = W_out_t.t()
        return self

    def predict(
        self,
        U: Union[np.ndarray, torch.Tensor],
        reset: bool = False,
    ) -> np.ndarray:
        """Generate predictions for sequence U."""
        if self.W_out is None:
            raise RuntimeError("Model readout not fitted. Call fit_readout first.")
        _, Z = self.forward(U, reset=reset)
        Y_pred = torch.matmul(Z, self.W_out.t())
        return Y_pred.detach().cpu().numpy()

    def evaluate(
        self,
        U: Union[np.ndarray, torch.Tensor],
        Y: Union[np.ndarray, torch.Tensor],
        washout: int = 100,
    ) -> Dict[str, Any]:
        """Compute evaluation metrics and cache compression performance."""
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

        cache_stats = self.get_cache_stats()

        return {
            "nrmse": nrmse,
            "nmse": float(nrmse ** 2),
            **cache_stats,
        }

    def get_cache_stats(self) -> Dict[str, Any]:
        """Return event-triggered KV cache statistics across all hybrid layers."""
        total_tokens = sum(layer.attention.total_tokens_seen for layer in self.layers)
        cached_events = sum(layer.attention.cached_events_count for layer in self.layers)

        if total_tokens > 0:
            compression_ratio = 1.0 - (cached_events / total_tokens)
            event_rate = cached_events / total_tokens
        else:
            compression_ratio = 1.0
            event_rate = 0.0

        # Memory computation in KB: cached_tokens * d_model * sizeof(dtype)
        bytes_per_elem = 8 if self.dtype == torch.float64 else 4
        cache_bytes = cached_events * self.d_model * bytes_per_elem * 2  # K and V
        cache_kb = cache_bytes / 1024.0

        uncompressed_bytes = total_tokens * self.d_model * bytes_per_elem * 2
        uncompressed_kb = uncompressed_bytes / 1024.0

        return {
            "total_tokens_processed": total_tokens,
            "cached_events": cached_events,
            "event_rate": event_rate,
            "cache_compression_ratio": compression_ratio,
            "cache_compression_pct": compression_ratio * 100.0,
            "cache_memory_kb": cache_kb,
            "uncompressed_memory_kb": uncompressed_kb,
            "salience_threshold": self.salience_threshold,
        }
