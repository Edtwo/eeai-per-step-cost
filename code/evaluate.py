"""Closed-loop evaluation of trained checkpoints in TablePix.

python evaluate.py --name sst_k16 --seed 0 [--precision fp32|fp16|int8|int4] [--mode recompute|kv]
Writes ../results/eval/<name>_s<seed>_<precision>_<mode>.json
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn

from env import BatchEnv, HORIZON, TASKS, instruction_ids
from models import build
from train import CKPT, RES, SUITE_TASKS, VARIANTS, WINDOW, context

EVAL_EPS = 50  # per task
EVAL_SEED = 12345


@torch.no_grad()
def fake_quant_(model, bits, group=32):
    """Weight-only post-training quantization of nn.Linear layers (simulated in fp32).
    int8: symmetric per-output-channel. int4: asymmetric, group-wise along input dim (g=32),
    matching the layout used by the int4 weight-only GEMM kernel in bench.py."""
    for m in model.modules():
        if isinstance(m, nn.Linear):
            o, i = m.weight.shape
            # same skip rule as the packed kernels in bench.py: tiny layers stay in floating point
            if (bits == 4 and (i % 64 or o % 8)) or (bits == 8 and (o % 32 or i % 32)):
                continue
            W = m.weight.data
            if bits == 8:
                s = W.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
                m.weight.data = (W / s).round().clamp(-128, 127) * s
            else:
                o, i = W.shape
                Wg = W.view(o, i // group, group)
                lo, hi = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
                s = (hi - lo).clamp(min=1e-8) / 15
                q = ((Wg - lo) / s).round().clamp(0, 15)
                m.weight.data = (q * s + lo).view(o, i)
    return model


def load(name, seed, precision, device):
    cfg = VARIANTS[name]
    model = build(cfg)
    model.load_state_dict(torch.load(os.path.join(CKPT, f"{name}_s{seed}.pt"), map_location="cpu"))
    if precision == "int8":
        fake_quant_(model, 8)
    elif precision == "int4":
        fake_quant_(model, 4)
    model = model.to(device).eval()
    if precision == "fp16":
        model = model.half()
    return model, cfg


@torch.no_grad()
def rollout(model, device, mode="recompute", record_tokens=False, n_eps=None, seed=EVAL_SEED, window=WINDOW, chunk=None):
    n_eps = n_eps or 300 // len(SUITE_TASKS)  # 300 evaluation episodes per suite
    tasks = np.repeat(np.asarray(SUITE_TASKS), n_eps)
    env = BatchEnv(tasks, np.random.default_rng(seed))
    ids = torch.from_numpy(np.stack([instruction_ids(t) for t in tasks])).to(device)
    # chunk: step the model on groups of environments (same episodes, smaller caches); None = all at once
    groups = [slice(i, i + (chunk or len(tasks))) for i in range(0, len(tasks), chunk or len(tasks))]
    sts = [model.stream_init(ids[g], window=window, mode=mode) for g in groups]
    obs = env.render()
    tok_log = []
    for t in range(HORIZON):
        img = torch.from_numpy(obs).to(device)
        prop = torch.from_numpy(env.proprio()).to(device)
        if next(model.head.parameters()).dtype == torch.float16:
            prop = prop.half()
        a = np.concatenate([model.stream_step(st, img[g], prop[g]).float().cpu().numpy() for st, g in zip(sts, groups)])
        if chunk and device.type == "mps":
            torch.mps.empty_cache()  # growing caches change shape every step; release stale blocks
        a[:, 2] = np.sign(a[:, 2])
        if record_tokens and hasattr(model, "_last_idx"):
            tok_log.append(dict(t=t, idx=model._last_idx.cpu().numpy(), phase=env.phase(), active=~env.success,
                                grip=env.grip.copy(), blocks=env.blocks.copy(), pads=env.pads.copy(),
                                tb=env.target_block.copy(), tp=env.target_pad.copy(), obs=obs[:8].copy()))
        obs = env.step(a)
        if env.success.all():
            break
    per_task = [float(env.success[tasks == k].mean()) for k in SUITE_TASKS]
    return dict(success=float(env.success.mean()), per_task=per_task,
                mean_steps=float(env.success_t[env.success].mean()) if env.success.any() else None), tok_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--mode", default="recompute")
    args = ap.parse_args()
    device = torch.device("mps")
    model, cfg = load(args.name, args.seed, args.precision, device)
    big = cfg["kind"] == "tf" and cfg.get("full")  # full-token caches over whole episodes: step 30 envs at a time
    res, _ = rollout(model, device, args.mode, window=context(cfg), chunk=30 if big else None)
    res.update(vars(args))
    out = os.path.join(RES, "eval")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, f"{args.name}_s{args.seed}_{args.precision}_{args.mode}.json"), "w"), indent=1)
    print(f"EVAL {args.name} s{args.seed} {args.precision} {args.mode}: success {res['success']:.3f}")


if __name__ == "__main__":
    main()
