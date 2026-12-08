#!/usr/bin/env python3
"""Rerun Path A with vectorized (batched) event-triggered screened attention; merge with AERC history."""
import os, sys, time, math, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/medlar/Projects/BalanceAccordance/path_a_hybrid_attention")
from hybrid_sona_attention import HybridSONAAttention

DEVICE = "cuda"; DUR = 60.0; SEQ = 32; CAP = 256
OUT = "/tmp/attn_compare"

text = Path("/home/medlar/Projects/screening/att_res/tinyshakespeare.txt").read_text(encoding="utf-8").lower()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
split = int(len(data) * 0.9)
train_data, val_data = data[:split], data[split:]

def sample_batch(d, B):
    idx = torch.randint(0, len(d) - SEQ - 1, (B,))
    x = torch.stack([d[i:i+SEQ] for i in idx])
    y = torch.stack([d[i+1:i+SEQ+1] for i in idx])
    return x, y

val_batches = [sample_batch(val_data, 64) for _ in range(6)]

@torch.no_grad()
def eval_loss(fwd, batches):
    tot, n = 0.0, 0
    for x, y in batches:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = fwd(x)
        tot += F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)).item()
        n += 1
    return tot / n

class PathACharLM(nn.Module):
    """Hybrid SONA Attention with batched event-triggered KV cache (circular, FIFO)."""
    def __init__(self, V, D=132, H=4, L=2):
        super().__init__()
        torch.manual_seed(0)
        self.V, self.D, self.H, self.L = V, D, H, L
        self.core = HybridSONAAttention(n_inputs=V, d_model=D, n_heads=H, n_layers=L,
                                        n_outputs=V, target_compression=None,
                                        device=DEVICE, dtype=torch.float32)
        def to_param(mod, name):
            setattr(mod, name, nn.Parameter(getattr(mod, name).detach().clone()))
        to_param(self.core, "W_in_proj"); to_param(self.core, "b_in_proj")
        for layer in self.core.layers:
            for n in ("W_q", "W_k", "W_v", "W_o"):
                to_param(layer.attention, n)
            for n in ("W_mlp1", "b_mlp1", "W_mlp2", "b_mlp2"):
                to_param(layer, n)
        self.d_feat = D + V + 1
        self.W_out = nn.Parameter(torch.randn(V, self.d_feat, device=DEVICE) * 0.02)

    def forward(self, x):  # (B,T) -> (B,T,V)
        B, T = x.shape
        D, H, dk = self.D, self.H, self.D // self.H
        U = F.one_hot(x, self.V).float()
        h = [torch.zeros(B, D, device=DEVICE) for _ in range(self.L)]
        kc = torch.zeros(self.L, B, CAP, D, device=DEVICE)
        vc = torch.zeros(self.L, B, CAP, D, device=DEVICE)
        cnt = torch.zeros(self.L, B, dtype=torch.long, device=DEVICE)
        pos = torch.arange(CAP, device=DEVICE)
        logits = []
        for t in range(T):
            xin = U[:, t] @ self.core.W_in_proj.t() + self.core.b_in_proj
            for l, layer in enumerate(self.core.layers):
                sona, att = layer.sona, layer.attention
                hp = h[l]
                pre = xin @ sona.W_in.t() + hp @ sona.Q.t() + sona.bias
                hn = (1 - sona.leaking_rate) * hp + sona.leaking_rate * torch.tanh(pre)
                gate = torch.sigmoid(xin @ sona.W_gate.t() + hp @ sona.U_gate.t() + sona.b_gate)
                innov = (hn - hp @ sona.Q.t()).norm(dim=1) / math.sqrt(D)
                sal = 0.5 * gate.mean(1) + 0.5 * innov
                h[l] = hn
                h1 = layer.ln1(xin + hn)
                with torch.no_grad():
                    d = sal.mean() - att.salience_mean
                    att.salience_mean.add_(0.02 * d)
                    att.salience_var.mul_(0.98).add_(0.02 * d * d)
                thresh = (float(att.salience_mean.item()) + 1.65 * math.sqrt(max(1e-6, float(att.salience_var.item())))
                          if att.total_tokens_seen > 15 else att.salience_threshold)
                att.total_tokens_seen += B
                ev = sal > thresh                      # (B,)
                att.cached_events_count += int(ev.sum().item())
                slot = (cnt[l] % CAP)                  # (B,)
                bidx = torch.arange(B, device=DEVICE)
                kc[l, bidx[ev], slot[ev]] = (h1[ev] @ att.W_k.t())
                vc[l, bidx[ev], slot[ev]] = (h1[ev] @ att.W_v.t())
                cnt[l] += ev.long()
                M = cnt[l].clamp(max=CAP)              # (B,)
                K = kc[l].view(B, CAP, H, dk).permute(0, 2, 1, 3)   # (B,H,CAP,dk)
                Vm = vc[l].view(B, CAP, H, dk).permute(0, 2, 1, 3)
                q = (h1 @ att.W_q.t()).view(B, H, 1, dk)
                sim = q @ K.transpose(-1, -2) / math.sqrt(dk)      # (B,H,1,CAP)
                rel = F.relu(sim - att.theta_screen)
                valid = (pos[None, None, None, :] < M[:, None, None, None])  # (B,1,1,CAP)
                rel = rel * valid
                rs = rel.sum(-1, keepdim=True)
                w = torch.where(rs > 1e-6, rel / (rs + 1e-8), torch.zeros_like(rel))
                ctx = (w @ Vm).view(B, D)
                out = ctx @ att.W_o.t()
                h2 = layer.ln2(h1 + out)
                mlp = F.gelu(h2 @ layer.W_mlp1.t() + layer.b_mlp1) @ layer.W_mlp2.t() + layer.b_mlp2
                xin = h2 + mlp
            feats = torch.cat([torch.ones(B, 1, device=DEVICE), U[:, t], xin], dim=1)
            logits.append(feats @ self.W_out.t())
        return torch.stack(logits, dim=1)

pa = PathACharLM(V).to(DEVICE)
n_pa = sum(p.numel() for p in pa.parameters())
print(f"Path A trainable params: {n_pa}", flush=True)

opt = torch.optim.Adam(pa.parameters(), lr=1e-3)
hist = {"t": [], "train": [], "test": []}
ema = None; step = 0; t0 = time.monotonic(); last_ev = 0.0
while time.monotonic() - t0 < DUR:
    x, y = sample_batch(train_data, 64)
    x, y = x.to(DEVICE), y.to(DEVICE)
    logits = pa(x)
    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
    step += 1
    el = time.monotonic() - t0
    if el - last_ev >= 4.0:
        te = eval_loss(pa, val_batches)
        hist["t"].append(round(el, 1)); hist["train"].append(ema); hist["test"].append(te)
        last_ev = el
        print(f"[PathA] t={el:5.1f}s step={step:4d} train={ema:.4f} test={te:.4f}", flush=True)

# merge with AERC history and re-plot
hist_path = Path(f"{OUT}/history.json")
summary = json.loads(hist_path.read_text()) if hist_path.exists() else {}
summary["PathA"] = {"params": n_pa, "steps": step,
                    "final_train": hist["train"][-1], "final_test": hist["test"][-1], "hist": hist}
hist_path.write_text(json.dumps(summary, indent=1))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "hist"} for k, v in summary.items()}, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ha, hb = summary["AERC"]["hist"], summary["PathA"]["hist"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, key, title in [(axes[0], "train", "Train loss (EMA)"), (axes[1], "test", "Test loss")]:
    ax.plot(ha["t"], ha[key], "o-", label=f"AERC ({summary['AERC']['params']/1e3:.0f}k)", color="tab:blue")
    ax.plot(hb["t"], hb[key], "s-", label=f"Path A SONA-Attn ({summary['PathA']['params']/1e3:.0f}k)", color="tab:orange")
    ax.set_xlabel("wall time (s)"); ax.set_ylabel("cross-entropy"); ax.set_title(title)
    ax.legend(); ax.grid(alpha=0.3)
fig.suptitle("Char-level next-char prediction (tinyshakespeare, seq=32) — 60s training each")
fig.tight_layout()
fig.savefig(f"{OUT}/loss_curves.png", dpi=130)
print(f"saved {OUT}/loss_curves.png")
