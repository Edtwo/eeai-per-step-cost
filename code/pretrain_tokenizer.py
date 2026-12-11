"""Stage 1: pretrain the shared FiLM visual tokenizer with single-frame behaviour cloning.

A light readout (instruction token + 2 attention blocks over the N visual tokens) predicts the
expert action from one frame; afterwards only the tokenizer is kept and frozen for all policies.
"""
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import Block, LangEncoder, Tokenizer, n_params
from train import BASE, RES, Sampler, load_data

STEPS, BATCH, LR = 4000, 256, 5e-4


class Pretrain(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.tok = Tokenizer(d, BASE["vocab"])
        self.lang = LangEncoder(BASE["vocab"], d)
        self.blocks = nn.ModuleList([Block(d, 4) for _ in range(2)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.prop = nn.Linear(3, d)

    def forward(self, o, ids, p):
        l = self.lang(ids) + self.prop(p)
        x = torch.cat([l[:, None], self.tok(o, self.tok.film_lang(ids))], 1)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x[:, 0]))

    # streaming interface so the single-frame policy can be rolled out by evaluate.rollout
    def stream_init(self, ids, window=None, mode=None):
        return dict(ids=ids)

    @torch.no_grad()
    def stream_step(self, st, img, prop):
        return self(img, st["ids"], prop)


def frames(s, B, g, device):
    e = torch.randint(0, s.E, (B,), generator=g).to(device)
    t = (torch.rand(B, generator=g).to(device) * s.len[e]).long()
    return s.obs[e, t], s.act[e, t], s.ids[e], s.prop[e, t]


def main():
    device = torch.device("mps")
    torch.manual_seed(0)
    tr, va = load_data()
    S, V = Sampler(tr, device), Sampler(va, device)
    m = Pretrain().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    for i in range(STEPS):
        o, a, ids, p = frames(S, BATCH, g, device)
        loss = F.mse_loss(m(o, ids, p), a)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 250 == 0 or i == STEPS - 1:
            with torch.no_grad():
                o, a, ids, p = frames(V, 2048, torch.Generator().manual_seed(1), device)
                vl = F.mse_loss(m(o, ids, p), a).item()
            print(f"pretrain step {i} loss {loss.item():.4f} val {vl:.4f} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(RES, exist_ok=True)
    torch.save(m.tok.state_dict(), os.path.join(RES, "tokenizer.pt"))
    torch.save(m.state_dict(), os.path.join(RES, "single_frame.pt"))
    from evaluate import rollout  # closed-loop success of the single-frame (no-history) policy
    m.eval()
    res, _ = rollout(m, device)
    os.makedirs(os.path.join(RES, "eval"), exist_ok=True)
    res.update(name="single_frame", seed=0, precision="fp32", mode="recompute")
    json.dump(res, open(os.path.join(RES, "eval", "single_frame_s0_fp32_recompute.json"), "w"), indent=1)
    print("single-frame closed-loop success", res["success"], flush=True)
    json.dump(dict(val_mse_single_frame=vl, steps=STEPS, batch=BATCH, tokenizer_params=n_params(m.tok),
                   time_s=time.time() - t0), open(os.path.join(RES, "tokenizer.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
