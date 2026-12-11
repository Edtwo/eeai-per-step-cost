"""Stage 2: behaviour-cloning training of every policy head on frozen tokenizer outputs.

python train.py --name sst_k16 --seed 0
Requires ../results/tokenizer.pt (pretrain_tokenizer.py). All policies share the identical frozen
tokenizer; frame tokens are precomputed once per run. Checkpoints + val MSE go to ../results/ckpt/.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from env import MEM_TASKS, STD_TASKS, collect_demos, instruction_ids
from models import build, n_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
# SUITE=std (default): spatial-grounding tasks 0-5.  SUITE=mem: memory-cued tasks 6-8 (own tokenizer/results).
SUITE = os.environ.get("SUITE", "std")
SUITE_TASKS = STD_TASKS if SUITE == "std" else MEM_TASKS
RES = os.path.join(ROOT, "results") if SUITE == "std" else os.path.join(ROOT, "results", "mem")
CKPT = os.path.join(RES, "ckpt")
WINDOW = 10  # context (frames) for windowed models during training

BASE = dict(d=128, heads=4, vocab=11 if SUITE == "std" else 12)
VARIANTS = {
    # transformer VLA baseline (full 64 tokens / frame)
    "tf": dict(kind="tf", layers=4, **BASE),
    # transformer + the same instruction-query token selection (k=16)
    "tf_prune16": dict(kind="tf", layers=4, prune_k=16, **BASE),
    # proposed: sparse-token SSM policy (instruction-query attention selection)
    "sst_k4": dict(kind="sst", k=4, **BASE),
    "sst_k8": dict(kind="sst", k=8, **BASE),
    "sst_k16": dict(kind="sst", k=16, **BASE),
    "sst_k32": dict(kind="sst", k=32, **BASE),
    "sst_k64": dict(kind="sst", k=64, scorer="learned", **BASE),  # no pruning (all 64 tokens)
    # selection-criterion ablations
    "sst_k16_mlp": dict(kind="sst", k=16, scorer="learned", **BASE),
    "sst_k16_random": dict(kind="sst", k=16, scorer="random", **BASE),
    "sst_k16_norm": dict(kind="sst", k=16, scorer="norm", **BASE),
    # controls applied AFTER the shared full-token selector block (only the ranking rule differs)
    "sst_k0": dict(kind="sst", k=0, **BASE),
    "sst_k16_post_random": dict(kind="sst", k=16, scorer="post_random", **BASE),
    "sst_k16_post_norm": dict(kind="sst", k=16, scorer="post_norm", **BASE),
    "sst_k16_post_mlp": dict(kind="sst", k=16, scorer="post_mlp", **BASE),
    # temporal-module ablation: causal attention over frame embeddings (window 10)
    "sst_k16_tempattn": dict(kind="sst", k=16, temporal="attn", **BASE),
    # full-context variants (trained on whole episodes, unbounded window at test time)
    "sst_k16_tempattn_full": dict(kind="sst", k=16, temporal="attn", full=True, **BASE),
    "tf_prune16_full": dict(kind="tf", layers=4, prune_k=16, full=True, **BASE),
    "tf_full": dict(kind="tf", layers=4, full=True, **BASE),  # all 64 tokens/frame, whole episode
    # round-3 baselines: fixed-state GRU head, and mean pooling of all tokens after the full-token block
    "sst_k16_gru": dict(kind="sst", k=16, temporal="gru", gru_layers=4, **BASE),
    "sst_meanpool": dict(kind="sst", k=64, pool="mean", **BASE),
    # frame-only head on the frozen tokenizer (no temporal module): single-frame reference, same budget
    "frame_k64": dict(kind="sst", k=64, temporal_layers=0, **BASE),
}


def context(cfg):
    """Frames of context at deployment: WINDOW for windowed models, unbounded (HORIZON+) otherwise."""
    return 128 if cfg.get("full") else WINDOW


def windowed(cfg):
    return (cfg["kind"] == "tf" or cfg.get("temporal") == "attn") and not cfg.get("full")


def load_data():
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "demos_v6.npz" if SUITE == "std" else "demos_mem_v1.npz")
    if not os.path.exists(path):
        n_tr, n_va = (300, 25) if SUITE == "std" else (600, 50)  # equal total demos per suite
        tr = collect_demos(n_tr, seed=1000, tasks=SUITE_TASKS)
        va = collect_demos(n_va, seed=2000, tasks=SUITE_TASKS)
        np.savez_compressed(path, **{f"tr_{k}": v for k, v in tr.items()}, **{f"va_{k}": v for k, v in va.items()})
    z = np.load(path)
    tr = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
    va = {k[3:]: z[k] for k in z.files if k.startswith("va_")}
    return tr, va


@torch.no_grad()
def tokenize(tok, d, device, chunk=2048):
    """Precompute frozen tokenizer outputs for every frame: (E,T,N,dim) fp16 on device."""
    obs = d["obs"]  # numpy uint8 (E,T,H,W,3); converted chunk by chunk to keep peak memory low
    E, T = obs.shape[:2]
    ids = torch.from_numpy(np.stack([instruction_ids(t) for t in d["task"]])).to(device)
    film = tok.film_lang(ids)
    out = torch.empty(E, T, tok.n, film.shape[-1], dtype=torch.float16, device=device)
    per = max(1, chunk // T)
    for e0 in range(0, E, per):
        e1 = min(E, e0 + per)
        x = torch.from_numpy(obs[e0:e1]).to(device).flatten(0, 1)
        out[e0:e1] = tok(x, film[e0:e1].repeat_interleave(T, 0)).half().view(e1 - e0, T, tok.n, -1)
    if device.type == "mps":
        torch.mps.empty_cache()
    return out


def load_tokenizer(model):
    model.tok.load_state_dict(torch.load(os.path.join(RES, "tokenizer.pt"), map_location="cpu"))
    model.tok.requires_grad_(False)
    model.tok.eval()
    return model


class Sampler:
    def __init__(self, d, device):
        # uint8 frames (E,T,H,W,3) or precomputed tokens (E,T,N,dim)
        self.obs = d["obs"] if torch.is_tensor(d["obs"]) else torch.from_numpy(d["obs"]).to(device)
        self.act = torch.from_numpy(d["act"]).to(device)
        self.prop = torch.from_numpy(d["prop"]).to(device)
        self.len = torch.from_numpy(d["len"]).to(device)
        self.ids = torch.from_numpy(np.stack([instruction_ids(t) for t in d["task"]])).to(device)
        self.E, self.Tmax = self.obs.shape[:2]
        self.device = device

    def windows(self, B, T, g):
        e = torch.randint(0, self.E, (B,), generator=g).to(self.device)
        L = self.len[e]
        s = (torch.rand(B, generator=g).to(self.device) * (L - T + 1).clamp(min=1)).long()
        idx = s[:, None] + torch.arange(T, device=self.device)[None]
        mask = idx < L[:, None]
        idx = torch.minimum(idx, L[:, None] - 1)
        return self.obs[e[:, None], idx], self.act[e[:, None], idx], self.ids[e], idx, mask, self.prop[e[:, None], idx]

    def episodes(self, B, g, fixed=False):
        e = torch.randint(0, self.E, (B,), generator=g).to(self.device)
        # fixed=True pads every batch to the dataset length: constant tensor shapes avoid MPS allocator
        # fragmentation for attention over whole episodes (padding is masked and causally inert)
        T = self.Tmax if fixed else int(self.len[e].max())
        idx = torch.arange(T, device=self.device)[None].expand(B, T)
        mask = idx < self.len[e][:, None]
        return self.obs[e, :T], self.act[e, :T], self.ids[e], idx, mask, self.prop[e, :T]


def batch_loss(model, cfg, smp, g, bsz):
    if windowed(cfg):
        o, a, ids, ts, m, p = smp.windows(bsz["win"], WINDOW, g)
    else:
        o, a, ids, ts, m, p = smp.episodes(bsz["ep"], g, fixed=cfg["kind"] == "tf")
    pred = model(o.float(), ids, ts, p)
    err = ((pred - a) ** 2).mean(-1)
    return (err * m).sum() / m.sum()


@torch.no_grad()
def val_mse(model, cfg, smp, device):
    """Teacher-forced action MSE on held-out demos (full episodes; windowed models use sliding windows)."""
    model.eval()
    if device.type == "mps":
        torch.mps.empty_cache()
    tot, cnt = 0.0, 0
    chunk = 5 if (cfg["kind"] == "tf" and cfg.get("full")) else 25  # full-token attention over episodes
    for e0 in range(0, smp.E, chunk):
        e = torch.arange(e0, min(e0 + chunk, smp.E), device=device)
        T = int(smp.len[e].max())
        o, a, ids, p = smp.obs[e, :T].float(), smp.act[e, :T], smp.ids[e], smp.prop[e, :T]
        m = torch.arange(T, device=device)[None] < smp.len[e][:, None]
        if not windowed(cfg):
            ts = torch.arange(T, device=device)[None].expand(len(e), -1)
            pred = model(o, ids, ts, p)
        else:
            preds = []
            for t in range(T):
                s = max(0, t - WINDOW + 1)
                ts = torch.arange(s, t + 1, device=device)[None].expand(len(e), -1)
                preds.append(model(o[:, s:t + 1], ids, ts, p[:, s:t + 1])[:, -1])
            pred = torch.stack(preds, 1)
        err = ((pred - a) ** 2).mean(-1)
        tot += float((err * m).sum())
        cnt += int(m.sum())
    model.train()
    model.tok.eval()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ep", type=int, default=16, help="episodes per batch for full-episode training")
    ap.add_argument("--accum", type=int, default=1, help="gradient-accumulation micro-batches per update")
    args = ap.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    cfg = VARIANTS[args.name]
    tr, va = load_data()
    model = load_tokenizer(build(cfg)).to(device)
    tr["obs"], va["obs"] = tokenize(model.tok, tr, device), tokenize(model.tok, va, device)  # frames -> frozen tokens
    import gc
    gc.collect()
    smp, vsmp = Sampler(tr, device), Sampler(va, device)
    model.train()
    model.tok.eval()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    g = torch.Generator().manual_seed(args.seed)
    # comparable supervision: 64 windows x 10 frames vs. 16 episodes x ~39 valid frames per step
    bsz = dict(win=64, ep=args.ep)
    t0 = time.time()
    k_target, anneal = model.k, int(0.4 * args.steps)
    for step in range(args.steps):
        if k_target < model.N:  # keep-ratio curriculum: k anneals linearly from N to k_target
            model.k = int(round(model.N + (k_target - model.N) * min(1.0, step / anneal)))
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):  # effective batch = accum x ep episodes
            loss = batch_loss(model, cfg, smp, g, bsz)
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 and device.type == "mps":
            torch.mps.empty_cache()  # keep the allocator cache small on a shared machine
        if step % 250 == 0 or step == args.steps - 1:
            print(f"{args.name} s{args.seed} step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    model.k = k_target
    mse = val_mse(model, cfg, vsmp, device)
    os.makedirs(CKPT, exist_ok=True)
    out = os.path.join(CKPT, f"{args.name}_s{args.seed}")
    torch.save(model.state_dict(), out + ".pt")
    json.dump(dict(name=args.name, seed=args.seed, cfg=cfg, val_mse=mse, params=n_params(model),
                   train_time_s=time.time() - t0, steps=args.steps), open(out + ".json", "w"), indent=1)
    print(f"DONE {args.name} s{args.seed} val_mse {mse:.4f} params {n_params(model)} time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
