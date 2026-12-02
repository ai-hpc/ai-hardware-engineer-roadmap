"""In-context filtering: a looped transformer against the exact Kalman filter.

OPTIONAL (needs PyTorch). Every training sequence comes from a *new* random
linear-Gaussian system x_{t+1} = A x_t + w, y_t = C x_t + v (2 states, 1
output). The model sees y_1..y_t and predicts y_{t+1}; it never sees A, C, Q or
R, so it must identify the system in context and filter at the same time. The
Kalman filter that *knows* the system gives the optimal mean-squared error, so
the reported number is MSE(model) / MSE(Kalman) on held-out systems, per
position: 1.0 is optimal. Compared: a looped block (1 layer, R loops), an
unlooped 1-layer model, and an unlooped R-layer model (R times the parameters).

    python torch_looped_filter.py --steps 3000 --out results_filter.json   # CPU, a few minutes
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time

import torch
import torch.nn as nn


def random_systems(batch: int, gen: torch.Generator):
    rho = 0.80 + 0.18 * torch.rand(batch, generator=gen)                 # spectral radius in [0.80, 0.98]
    theta = math.pi * torch.rand(batch, generator=gen)
    c, s = torch.cos(theta), torch.sin(theta)
    a = rho[:, None, None] * torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    cm = torch.randn(batch, 1, 2, generator=gen)
    cm = cm / cm.norm(dim=-1, keepdim=True)
    q = 10 ** (-2 + 1.5 * torch.rand(batch, generator=gen))              # process noise variance
    r = 10 ** (-2 + 1.5 * torch.rand(batch, generator=gen))              # measurement noise variance
    return a, cm, q, r


def simulate(a, cm, q, r, steps: int, gen: torch.Generator):
    batch = a.shape[0]
    x = torch.randn(batch, 2, 1, generator=gen) * torch.sqrt(q)[:, None, None] * 3
    ys = []
    for _ in range(steps):
        ys.append((cm @ x).squeeze(-1).squeeze(-1) + torch.sqrt(r) * torch.randn(batch, generator=gen))
        x = a @ x + torch.sqrt(q)[:, None, None] * torch.randn(batch, 2, 1, generator=gen)
    return torch.stack(ys, 1)                                             # (B, T)


def kalman_predictions(a, cm, q, r, ys, x0_var):
    """One-step-ahead predictions ŷ_{t+1|t} of the filter that knows the system (batched)."""
    batch, steps = ys.shape
    eye = torch.eye(2).expand(batch, 2, 2)
    x = torch.zeros(batch, 2, 1)
    p = eye * x0_var[:, None, None]
    preds = []
    for t in range(steps):
        s = (cm @ p @ cm.transpose(1, 2)).squeeze(-1).squeeze(-1) + r
        k = (p @ cm.transpose(1, 2)) / s[:, None, None]
        innov = ys[:, t] - (cm @ x).squeeze(-1).squeeze(-1)
        x = x + k * innov[:, None, None]
        p = (eye - k @ cm) @ p
        x, p = a @ x, a @ p @ a.transpose(1, 2) + q[:, None, None] * eye
        preds.append((cm @ x).squeeze(-1).squeeze(-1))
    return torch.stack(preds, 1)                                          # prediction of y_{t+1}


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class Predictor(nn.Module):
    def __init__(self, d: int, heads: int, layers: int, loops: int, steps: int):
        super().__init__()
        self.inp = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.zeros(steps, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.loops = loops
        self.loop_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, ys):
        steps = ys.shape[1]
        mask = torch.triu(torch.ones(steps, steps, dtype=torch.bool), 1)
        x0 = self.inp(ys[..., None]) + self.pos[:steps]
        x = x0
        for k in range(self.loops):
            if k:
                x = self.loop_norm(x + x0)                                   # input injection between loops
            for block in self.blocks:
                x = block(x, mask)
        return self.out(x).squeeze(-1)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps-per-seq", type=int, default=32)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    t_len = args.steps_per_seq
    variants = {"looped_1_layer_x%d" % args.loops: (1, args.loops), "unlooped_1_layer": (1, 1),
                "unlooped_%d_layers" % args.loops: (args.loops, 1)}
    eval_gen = torch.Generator().manual_seed(99_999)
    a, cm, q, r = random_systems(2000, eval_gen)
    ys_eval = simulate(a, cm, q, r, t_len + 1, eval_gen)
    kf = kalman_predictions(a, cm, q, r, ys_eval[:, :-1], 9 * q)
    kf_mse = ((kf - ys_eval[:, 1:]) ** 2).mean(0)
    results = {"config": vars(args), "torch": torch.__version__, "python": platform.python_version(),
               "kalman_mse_by_position": [round(v, 5) for v in kf_mse.tolist()],
               "last_observation_ratio": round(((ys_eval[:, :-1] - ys_eval[:, 1:]) ** 2).mean().item() / kf_mse.mean().item(), 3),
               "models": {}}
    for name, (layers, loops) in variants.items():
        gen = torch.Generator().manual_seed(args.seed + layers * 10 + loops)
        model = Predictor(args.d, args.heads, layers, loops, t_len)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        t0 = time.time()
        for step in range(args.steps):
            sa, sc, sq, sr = random_systems(args.batch, gen)
            ys = simulate(sa, sc, sq, sr, t_len + 1, gen)
            loss = ((model(ys[:, :-1]) - ys[:, 1:]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % max(1, args.steps // 5) == 0:
                print(f"  {name} step {step:5d} loss {loss.item():.4f}", flush=True)
        with torch.no_grad():
            mse = ((model(ys_eval[:, :-1]) - ys_eval[:, 1:]) ** 2).mean(0)
        ratio = (mse / kf_mse).tolist()
        results["models"][name] = {"parameters": sum(t.numel() for t in model.parameters()),
                                   "train_seconds": round(time.time() - t0, 1),
                                   "mse_ratio_overall": round(mse.mean().item() / kf_mse.mean().item(), 4),
                                   "mse_ratio_positions_1_4_8_16_32": [round(ratio[i - 1], 3) for i in (1, 4, 8, 16, 32) if i <= t_len]}
        print(name, json.dumps(results["models"][name]), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
    return results


if __name__ == "__main__":
    main()
