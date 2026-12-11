"""Which visual tokens does the learned scorer keep, per manipulation phase?

Each 8x8-pixel token is labelled with the highest-priority scene entity it covers
(gripper > target block > distractor block > target pad > other pad > background), and we
report the retention rate (kept / present) per (phase, entity), averaged over closed-loop
rollouts of the k=16 SST policy for all training seeds. Uniform random selection retains k/N = 0.25.
"""
import json
import os
import sys

import numpy as np
import torch

from env import BLOCK_H, IMG, PAD_R, PHASES, _xx, _yy
from evaluate import load, rollout
from train import RES

ENTITIES = ["gripper", "target block", "distractor block", "target pad", "other pad", "background"]
P = 8  # patch size in pixels
G = IMG // P


def cell_labels(grip, blocks, pads, tb, tp):
    """-> (B, G*G) entity index per token."""
    B = grip.shape[0]
    ar = np.arange(B)
    masks = []
    r2 = (_xx[None] - grip[:, 0, None, None]) ** 2 + (_yy[None] - grip[:, 1, None, None]) ** 2
    masks.append(r2 < 0.032**2)

    def sq(pos):
        return (np.abs(_xx[None] - pos[:, 0, None, None]) < BLOCK_H) & (np.abs(_yy[None] - pos[:, 1, None, None]) < BLOCK_H)

    def disc(pos):
        return (_xx[None] - pos[:, 0, None, None]) ** 2 + (_yy[None] - pos[:, 1, None, None]) ** 2 < PAD_R**2

    masks.append(sq(blocks[ar, tb]))
    dm = np.zeros_like(masks[0])
    for j in range(3):
        other = tb != j
        dm |= sq(blocks[:, j]) & other[:, None, None]
    masks.append(dm)
    masks.append(disc(pads[ar, tp]))
    masks.append(disc(pads[ar, 1 - tp]))
    lab = np.full((B, G * G), len(ENTITIES) - 1)
    for e in reversed(range(len(masks))):  # higher priority overwrites
        cover = masks[e].reshape(B, G, P, G, P).sum((2, 4)).reshape(B, G * G) >= 6
        lab[cover] = e
    return lab


def main():
    device = torch.device("mps")
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    kept = np.zeros((len(PHASES), len(ENTITIES)))
    present = np.zeros_like(kept)
    spatial = np.zeros((len(PHASES), G * G))
    spatial_n = np.zeros(len(PHASES))
    examples = []
    for seed in seeds:
        model, _ = load("sst_k16", seed, "fp32", device)
        res, log = rollout(model, device, record_tokens=True)
        for rec in log:
            lab = cell_labels(rec["grip"], rec["blocks"], rec["pads"], rec["tb"], rec["tp"])
            keep = np.zeros_like(lab, dtype=bool)
            np.put_along_axis(keep, rec["idx"], True, axis=1)
            for b in np.where(rec["active"])[0]:
                ph = rec["phase"][b]
                for e in range(len(ENTITIES)):
                    m = lab[b] == e
                    present[ph, e] += m.sum()
                    kept[ph, e] += (keep[b] & m).sum()
                spatial[ph] += keep[b]
                spatial_n[ph] += 1
            if seed == seeds[0] and len(examples) < 64:
                examples.append(dict(t=rec["t"], obs=rec["obs"][:8], idx=rec["idx"][:8], phase=rec["phase"][:8]))
    rate = kept / np.maximum(present, 1)
    out = dict(entities=ENTITIES, phases=PHASES, retention=rate.tolist(), present=present.tolist(),
               kept_share=(kept / kept.sum(1, keepdims=True)).tolist(),
               area_share=(present / present.sum(1, keepdims=True)).tolist(),
               spatial=(spatial / spatial_n[:, None]).tolist(), seeds=seeds)
    json.dump(out, open(os.path.join(RES, "token_retention.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(RES, "token_examples.npz"),
                        t=np.array([e["t"] for e in examples]), obs=np.stack([e["obs"] for e in examples]),
                        idx=np.stack([e["idx"] for e in examples]), phase=np.stack([e["phase"] for e in examples]))
    print(np.round(rate, 3))


if __name__ == "__main__":
    main()
