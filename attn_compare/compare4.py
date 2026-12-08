#!/usr/bin/env python3
"""Variation 6: OAERC + direct reservoir-state skip into the readout head."""
import os, sys, time, math, json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda"; DUR = 60.0; SEQ = 32; OUT = "/tmp/attn_compare"
N, H, d_e = 160, 36, 32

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

class OAERCSkip(nn.Module):
    """Orthogonal leaky reservoir + AERC state-attention + skip of raw state into readout head."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        gen = torch.Generator().manual_seed(0)
        Hm = torch.randn(N, N, generator=gen, dtype=torch.float64)
        Q, R = torch.linalg.qr(Hm)
        ph = torch.diag(R).sign(); ph[ph == 0] = 1.0
        self.register_buffer("Q", ((Q * ph.unsqueeze(0)) * 0.98).float().to(DEVICE))
        self.register_buffer("W_in", ((torch.rand(N, d_e, generator=gen) * 2 - 1) * 0.5).float().to(DEVICE))
        self.register_buffer("b", ((torch.rand(N, generator=gen) * 2 - 1) * 0.1).float().to(DEVICE))
        self.register_buffer("alpha", torch.logspace(math.log10(0.2), math.log10(0.95), N).float().to(DEVICE))
        self.emb = nn.Embedding(V, d_e).to(DEVICE)
        self.fc1 = nn.Linear(N, H).to(DEVICE)
        self.fc2 = nn.Linear(H, H * N).to(DEVICE)
        self.head = nn.Sequential(nn.Linear(H + N, 256), nn.GELU(), nn.Linear(256, V)).to(DEVICE)

    def forward(self, x):
        B, T = x.shape
        e = self.emb(x)
        h = torch.zeros(B, N, device=DEVICE)
        outs = []
        for t in range(T):
            pre = e[:, t] @ self.W_in.t() + h @ self.Q.t() + self.b
            h = (1 - self.alpha) * h + self.alpha * torch.tanh(pre)
            ah = F.relu(self.fc1(h))
            W_att = self.fc2(ah).view(B, H, N)
            ro = torch.bmm(W_att, h.unsqueeze(-1)).squeeze(-1)   # (B,H)
            outs.append(self.head(torch.cat([ro, h], dim=1)))     # (B,V)
        return torch.stack(outs, dim=1)

m = OAERCSkip()
n = sum(p.numel() for p in m.parameters())
print(f"OAERC-skip params: {n}", flush=True)
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
hist = {"t": [], "train": [], "test": []}
ema = None; step = 0; t0 = time.monotonic(); last_ev = 0.0
while time.monotonic() - t0 < DUR:
    x, y = sample_batch(train_data, 256)
    logits = m(x.to(DEVICE))
    loss = F.cross_entropy(logits.reshape(-1, V), y.to(DEVICE).reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
    step += 1
    el = time.monotonic() - t0
    if el - last_ev >= 4.0:
        te = eval_loss(m, val_batches)
        hist["t"].append(round(el, 1)); hist["train"].append(ema); hist["test"].append(te)
        last_ev = el
        print(f"[OAERCskip] t={el:5.1f}s step={step:4d} train={ema:.4f} test={te:.4f}", flush=True)

results = json.loads(Path(f"{OUT}/history.json").read_text())
results["OAERCskip"] = {"params": n, "steps": step, "final_train": hist["train"][-1],
                        "final_test": hist["test"][-1], "hist": hist}
Path(f"{OUT}/history.json").write_text(json.dumps(results, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
colors = {"AERC": "tab:blue", "PathA": "tab:orange", "PathB": "tab:green", "PathC": "tab:red",
          "OAERC": "tab:purple", "OAERCskip": "tab:brown"}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, key, title in [(axes[0], "train", "Train loss (EMA)"), (axes[1], "test", "Test loss")]:
    for name, r in results.items():
        ax.plot(r["hist"]["t"], r["hist"][key], "o-", ms=3, label=f"{name} ({r['params']/1e3:.0f}k)", color=colors.get(name))
    ax.set_xlabel("wall time (s)"); ax.set_ylabel("cross-entropy"); ax.set_title(title)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.suptitle("Char-level next-char prediction (tinyshakespeare, seq=32) — 60s training each")
fig.tight_layout()
fig.savefig(f"{OUT}/loss_curves.png", dpi=130)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "hist"} for k, v in results.items()}, indent=1))
print(f"saved {OUT}/loss_curves.png")
