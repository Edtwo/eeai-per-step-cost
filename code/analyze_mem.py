"""TablePix-Mem: does a policy *remember* the marked pad, or just place the block somewhere?

For every memory-suite policy and seed, re-runs the 300 evaluation episodes (same seeds as evaluate.py)
and records the first release of the target block within PAD_R of either pad centre. Reports
  placed      fraction of episodes with such a release,
  pad_acc     fraction of placements on the *marked* pad (0.5 = guessing), with a binomial test,
  rand_ref    the success this policy would get by guessing the pad: placed x 0.5.
Run with SUITE=mem. Writes ../results/mem/pad_choice.json.
"""
import json
import math
import os

import numpy as np
import torch

from env import HORIZON, PAD_R, BatchEnv, instruction_ids
from evaluate import EVAL_SEED, load
from train import RES, SUITE_TASKS, VARIANTS, context

POLICIES = [("single_frame", [0], "recompute"), ("frame_k64", [0], "recompute"), ("tf", [0], "kv"),
            ("sst_k16_tempattn", [0], "kv"), ("tf_full", [0, 1, 2], "kv"), ("tf_prune16_full", [0, 1, 2], "kv"),
            ("sst_k16_tempattn_full", [0, 1, 2], "kv"), ("sst_k16", [0, 1, 2], "recompute"),
            ("sst_k16_gru", [0, 1, 2], "recompute"), ("sst_meanpool", [0, 1, 2], "recompute")]


def binom_two_sided(k, n, p=0.5):
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
    return min(1.0, sum(x for x in pk if x <= pk[k] + 1e-12))


def load_any(name, seed, device):
    if name == "single_frame":
        from pretrain_tokenizer import Pretrain
        m = Pretrain()
        m.load_state_dict(torch.load(os.path.join(RES, "single_frame.pt"), map_location="cpu"))
        return m.to(device).eval(), dict(kind="single"), 10
    m, cfg = load(name, seed, "fp32", device)
    return m, cfg, context(cfg)


@torch.no_grad()
def run(model, cfg, window, mode, device):
    tasks = np.repeat(np.asarray(SUITE_TASKS), 300 // len(SUITE_TASKS))
    env = BatchEnv(tasks, np.random.default_rng(EVAL_SEED))
    ids = torch.from_numpy(np.stack([instruction_ids(t) for t in tasks])).to(device)
    chunk = 30 if (cfg.get("kind") == "tf" and cfg.get("full")) else len(tasks)
    groups = [slice(i, i + chunk) for i in range(0, len(tasks), chunk)]
    sts = [model.stream_init(ids[g], window=window, mode=mode) for g in groups]
    B = len(tasks)
    ar = np.arange(B)
    placed = -np.ones(B, int)  # -1 none, 1 marked pad, 0 other pad
    grasped = np.zeros(B, bool)
    obs = env.render()
    for t in range(HORIZON):
        img = torch.from_numpy(obs).to(device)
        prop = torch.from_numpy(env.proprio()).to(device)
        a = np.concatenate([model.stream_step(st, img[g], prop[g]).float().cpu().numpy() for st, g in zip(sts, groups)])
        if chunk < B and device.type == "mps":
            torch.mps.empty_cache()
        a[:, 2] = np.sign(a[:, 2])
        was_holding = env.held == env.target_block
        obs = env.step(a)
        grasped |= env.held == env.target_block
        released = was_holding & (env.held != env.target_block) & (placed < 0)
        if released.any():
            bpos = env.blocks[ar, env.target_block]
            d_mark = np.linalg.norm(bpos - env.pads[ar, env.target_pad], axis=1)
            d_other = np.linalg.norm(bpos - env.pads[ar, 1 - env.target_pad], axis=1)
            placed[released & (d_mark < PAD_R)] = 1
            placed[released & (d_other < PAD_R) & (d_mark >= PAD_R)] = 0
    return dict(success=float(env.success.mean()), grasped=float(grasped.mean()),
                placed=float((placed >= 0).mean()), n_marked=int((placed == 1).sum()), n_other=int((placed == 0).sum()))


def main():
    device = torch.device("mps")
    out = []
    for name, seeds, mode in POLICIES:
        for seed in seeds:
            model, cfg, window = load_any(name, seed, device)
            r = run(model, cfg, window, mode, device)
            n = r["n_marked"] + r["n_other"]
            r.update(name=name, seed=seed, pad_acc=r["n_marked"] / n if n else None,
                     p_vs_guess=binom_two_sided(r["n_marked"], n), rand_ref=0.5 * r["placed"])
            out.append(r)
            print(f"{name:24s} s{seed} succ {r['success']:.3f} grasp {r['grasped']:.2f} placed {r['placed']:.2f} "
                  f"pad_acc {r['pad_acc'] if r['pad_acc'] is None else round(r['pad_acc'], 3)} (n={n}, p={r['p_vs_guess']:.2g}) "
                  f"rand_ref {r['rand_ref']:.3f}", flush=True)
            del model
            torch.mps.empty_cache()
    json.dump(out, open(os.path.join(RES, "pad_choice.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
