#!/usr/bin/env python3
"""
Train Path B (SONA-Hopfield) and Path C (Prime-Phase Subspaces) on the same char-LM task
(tinyshakespeare, seq=32, ~300k trainable params, 60s each), then Variation 5.
Protocol identical to AERC/PathA runs: Adam lr=1e-3, eval every 4s on fixed val batches.
"""
import os, sys, time, math, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/medlar/Projects/BalanceAccordance/path_b_hopfield_buffer")
sys.path.insert(0, "/home/medlar/Projects/BalanceAccordance/path_c_prime_phase_subspaces")
from sona_hopfield_memory import SONAHopfieldReservoir
from prime_phase_subspaces import MultiHeadPrimePhaseReservoir

DEVICE = "cuda"; DUR = 60.0; SEQ = 32; OUT = "/tmp/attn_compare"
N = 160; M_BANK = 64

text = Path("/home/medlar/Projects/screening/att_res/tinyshakespeare.txt").read_text(encoding="utf-8").lower()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
split = int(len(data) * 0.9)
train_data, val_data = data[:split], data[split:]

def sample_batch(d, B):
    idx = torch.randint(0, len(d) - SEQ - 1, (B,))
    return torch.stack([d[i:i+SEQ] for i in idx]), torch.stack([d[i+1:i+SEQ+1] for i in idx])

val_batches = [sample_batch(val_data, 64) for _ in range(6)]

@torch.no_grad()
def eval_loss(fwd, batches):
    tot, n = 0.0, 0
    for x, y in batches:
        logits = fwd(x.to(DEVICE))
        tot += F.cross_entropy(logits.reshape(-1, V), y.to(DEVICE).reshape(-1)).item()
        n += 1
    return tot / n

def train(fwd, params, tag, batch_size):
    opt = torch.optim.Adam(params, lr=1e-3)
    hist = {"t": [], "train": [], "test": []}
    ema = None; step = 0; t0 = time.monotonic(); last_ev = 0.0
    while time.monotonic() - t0 < DUR:
        x, y = sample_batch(train_data, batch_size)
        logits = fwd(x.to(DEVICE))
        loss = F.cross_entropy(logits.reshape(-1, V), y.to(DEVICE).reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
        step += 1
        el = time.monotonic() - t0
        if el - last_ev >= 4.0:
            te = eval_loss(fwd, val_batches)
            hist["t"].append(round(el, 1)); hist["train"].append(ema); hist["test"].append(te)
            last_ev = el
            print(f"[{tag}] t={el:5.1f}s step={step:4d} train={ema:.4f} test={te:.4f}", flush=True)
    return hist, step

def mlp_head(d_in, h, V):
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, V))

# ---------------- Path B: SONA reservoir + batched differentiable Hopfield bank ----------------
class PathBCharLM(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.core = SONAHopfieldReservoir(n_inputs=V, n_reservoir=N, n_outputs=V, memory_capacity=M_BANK,
                                          dtype=torch.float32, device=DEVICE)
        self.Q = self.core.Q; self.W_in = self.core.W_in; self.b = self.core.b
        self.W_gate = self.core.W_gate; self.b_gate = self.core.b_gate
        d_feat = 1 + V + N + N + V  # [1, u, x, x^2, m]
        self.head = mlp_head(d_feat, 680, V).to(DEVICE)

    def forward(self, x):  # (B,T) -> (B,T,V)
        B, T = x.shape
        U = F.one_hot(x, V).float()
        h = torch.zeros(B, N, device=DEVICE)
        K = torch.zeros(B, M_BANK, N, device=DEVICE)
        Vv = torch.zeros(B, M_BANK, V, device=DEVICE)
        cnt = torch.zeros(B, dtype=torch.long, device=DEVICE)
        arM = torch.arange(M_BANK, device=DEVICE)
        logits = []
        for t in range(T):
            u = U[:, t]                                   # (B,V)
            g = torch.sigmoid(u @ self.W_gate.t() + self.b_gate).clamp(0.05, 0.95)  # (B,N)
            sal = g.max(dim=1).values                     # (B,)
            # --- screened cosine retrieval (differentiable) ---
            active = arM[None, :] < cnt.clamp(max=M_BANK)[:, None]               # (B,M)
            h_u = h / h.norm(dim=1, keepdim=True).clamp(min=1e-12)
            K_n = K / K.norm(dim=2, keepdim=True).clamp(min=1e-12)
            sims = torch.einsum('bn,bmn->bm', h_u, K_n)                          # (B,M)
            sims = sims.masked_fill(~active, -1.0)
            rel = torch.clamp(sims - 0.30, min=0.0)
            valid = rel > 0
            w = torch.softmax(torch.where(valid, 8.0 * sims, torch.full_like(sims, -1e9)), dim=1)
            w = w * valid
            m = (w.unsqueeze(-1) * Vv).sum(1)                                    # (B,V)
            # --- reservoir update ---
            pre = u @ self.W_in.t() + h @ self.Q.t() + self.b
            h_new = (1 - g) * h + g * torch.tanh(pre)
            # --- event-driven Hebbian writes ---
            ev = sal > 0.50
            k_u = h_new / h_new.norm(dim=1, keepdim=True).clamp(min=1e-12)
            ksims = torch.einsum('bn,bmn->bm', k_u, K_n)
            ksims = ksims.masked_fill(~active, -1.0)
            maxsim, slot = ksims.max(dim=1)
            matched = ev & (cnt > 0) & (maxsim >= 0.85)
            if matched.any():
                mb = torch.nonzero(matched).squeeze(1)
                sl = slot[mb]
                upd = K[mb, sl] + 0.1 * (k_u[mb] - K[mb, sl])
                K[mb, sl] = upd / upd.norm(dim=1, keepdim=True).clamp(min=1e-12)
                Vv[mb, sl] += 0.1 * (u[mb] - Vv[mb, sl])
            new_ev = ev & ~matched
            if new_ev.any():
                nb = torch.nonzero(new_ev).squeeze(1)
                s = (cnt[nb] % M_BANK)
                K[nb, s] = k_u[nb]; Vv[nb, s] = u[nb]
                cnt[nb] += 1
            h = h_new
            feats = torch.cat([torch.ones(B, 1, device=DEVICE), u, h, h * h, m], dim=1)
            logits.append(self.head(feats))
        return torch.stack(logits, dim=1)

# ---------------- Path C: prime-phase block-diagonal reservoir ----------------
class PathCCharLM(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.core = MultiHeadPrimePhaseReservoir(n_inputs=V, n_reservoir=N, n_outputs=V, n_heads=5,
                                                 quadratic_features=True, spectral_radius=0.95,
                                                 leaking_rate=(0.2, 0.95), dtype=torch.float32, device=DEVICE, seed=0)
        self.W = self.core.W; self.W_in = self.core.W_in
        self.bias = self.core.bias; self.alpha = self.core.alpha_vector
        d_feat = 1 + 2 * V + 2 * N  # [1, u, u_prev, x, x^2]
        self.head = mlp_head(d_feat, 680, V).to(DEVICE)

    def forward(self, x):
        B, T = x.shape
        U = F.one_hot(x, V).float()
        h = torch.zeros(B, N, device=DEVICE)
        u_prev = U[:, 0]
        logits = []
        for t in range(T):
            u = U[:, t]
            pre = h @ self.W.t() + u @ self.W_in.t() + self.bias
            h = (1 - self.alpha) * h + self.alpha * torch.tanh(pre)
            feats = torch.cat([torch.ones(B, 1, device=DEVICE), u, u_prev, h, h * h], dim=1)
            logits.append(self.head(feats))
            u_prev = u
        return torch.stack(logits, dim=1)

# ---------------- Variation 5: Orthogonal-reservoir AERC (OAERC) ----------------
class OAERC(nn.Module):
    """Frozen Haar-orthogonal leaky reservoir + AERC-style state-attention head + trainable embedding."""
    def __init__(self, N=160, H=42, d_e=32):
        super().__init__()
        torch.manual_seed(0)
        self.N, self.H, self.d_e = N, H, d_e
        gen = torch.Generator().manual_seed(0)
        Hm = torch.randn(N, N, generator=gen, dtype=torch.float64)
        Q, R = torch.linalg.qr(Hm)
        ph = torch.diag(R).sign(); ph[ph == 0] = 1.0
        Q = (Q * ph.unsqueeze(0)) * 0.98
        self.register_buffer("Q", Q.float().to(DEVICE))
        self.register_buffer("W_in", ((torch.rand(N, d_e, generator=gen) * 2 - 1) * 0.5).float().to(DEVICE))
        self.register_buffer("b", ((torch.rand(N, generator=gen) * 2 - 1) * 0.1).float().to(DEVICE))
        # per-neuron log-spaced leaking rates (multi-timescale)
        self.register_buffer("alpha", torch.logspace(math.log10(0.2), math.log10(0.95), N).float().to(DEVICE))
        self.emb = nn.Embedding(V, d_e).to(DEVICE)
        self.fc1 = nn.Linear(N, H).to(DEVICE)
        self.fc2 = nn.Linear(H, H * N).to(DEVICE)
        self.W_out = nn.Linear(H, V).to(DEVICE)

    def forward(self, x):  # (B,T) -> (B,T,V)
        B, T = x.shape
        e = self.emb(x)                       # (B,T,d_e)
        h = torch.zeros(B, self.N, device=DEVICE)
        ro_all = []
        for t in range(T):
            pre = e[:, t] @ self.W_in.t() + h @ self.Q.t() + self.b
            h = (1 - self.alpha) * h + self.alpha * torch.tanh(pre)
            ah = F.relu(self.fc1(h))          # (B,H)
            W_att = self.fc2(ah).view(B, self.H, self.N)
            ro_all.append(torch.bmm(W_att, h.unsqueeze(-1)).squeeze(-1))  # (B,H)
        ro = torch.stack(ro_all, dim=1)       # (B,T,H)
        return self.W_out(ro)

results = {}
hist_path = Path(f"{OUT}/history.json")
if hist_path.exists():
    results = json.loads(hist_path.read_text())

pb = PathBCharLM()
n_pb = sum(p.numel() for p in pb.parameters())
print(f"Path B trainable params: {n_pb}", flush=True)
h, s = train(pb, pb.parameters(), "PathB", 128)
results["PathB"] = {"params": n_pb, "steps": s, "final_train": h["train"][-1], "final_test": h["test"][-1], "hist": h}

pc = PathCCharLM()
n_pc = sum(p.numel() for p in pc.parameters())
print(f"Path C trainable params: {n_pc}", flush=True)
h, s = train(pc, pc.parameters(), "PathC", 256)
results["PathC"] = {"params": n_pc, "steps": s, "final_train": h["train"][-1], "final_test": h["test"][-1], "hist": h}

oa = OAERC()
n_oa = sum(p.numel() for p in oa.parameters())
print(f"OAERC trainable params: {n_oa}", flush=True)
h, s = train(oa, oa.parameters(), "OAERC", 256)
results["OAERC"] = {"params": n_oa, "steps": s, "final_train": h["train"][-1], "final_test": h["test"][-1], "hist": h}

hist_path.write_text(json.dumps(results, indent=1))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "hist"} for k, v in results.items()}, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
colors = {"AERC": "tab:blue", "PathA": "tab:orange", "PathB": "tab:green", "PathC": "tab:red", "OAERC": "tab:purple"}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, key, title in [(axes[0], "train", "Train loss (EMA)"), (axes[1], "test", "Test loss")]:
    for name, r in results.items():
        ax.plot(r["hist"]["t"], r["hist"][key], "o-", ms=3, label=f"{name} ({r['params']/1e3:.0f}k)", color=colors.get(name))
    ax.set_xlabel("wall time (s)"); ax.set_ylabel("cross-entropy"); ax.set_title(title)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.suptitle("Char-level next-char prediction (tinyshakespeare, seq=32) — 60s training each")
fig.tight_layout()
fig.savefig(f"{OUT}/loss_curves.png", dpi=130)
print(f"saved {OUT}/loss_curves.png")
