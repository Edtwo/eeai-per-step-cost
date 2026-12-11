"""Per-control-step latency and memory benchmark (batch 1, streaming inference).

Two architecture scales:
  small : the trained policies (d=128, 64x64 image, 64 tokens/frame)
  large : deployment-scale proxy (d=512, 8 heads, 224x224 image, 14px patches -> 256 tokens/frame,
          transformer depth 8; SST depth matched by parameters). Random weights: latency/memory
          depend only on architecture.
Context lengths T in {10, 50, 100}. Precisions: fp32, fp16, int8 / int4 weight-only (real MPS kernels).
"""
import json
import os
import statistics
import sys
import time

import torch
import torch.nn as nn

from models import SSTPolicy, TFPolicy, n_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = [1, 2, 10, 50, 100]
N_TIMED = 100
MEM_LIMIT = 4e9  # skip configs whose materialised attention scores alone exceed this


class QLinear(nn.Module):
    """Weight-only quantised linear using PyTorch's packed int8 / int4 GEMM kernels."""

    def __init__(self, lin, bits, group=32):
        super().__init__()
        W = lin.weight.data.float()
        self.bits, self.group = bits, group
        self.out_f, self.in_f = W.shape
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.half(), requires_grad=False)
        dev = W.device
        if bits == 8:
            s = W.abs().amax(1).clamp(min=1e-8) / 127
            self.register_buffer("q", (W / s[:, None]).round().clamp(-128, 127).to(torch.int8))
            self.register_buffer("s", s.half())
        else:
            o, i = W.shape
            Wg = W.view(o, i // group, group)
            lo, hi = Wg.amin(-1), Wg.amax(-1)
            s = (hi - lo).clamp(min=1e-8) / 15
            q = ((Wg - lo[..., None]) / s[..., None]).round().clamp(0, 15).view(o, i).to(torch.int32)
            wu = ((q[:, ::2] << 4) | q[:, 1::2]).to(torch.uint8)
            self.register_buffer("q", torch.ops.aten._convert_weight_to_int4pack(wu.to(dev), 2))
            zero = lo + 8 * s  # kernel computes (q - 8) * scale + zero
            self.register_buffer("sz", torch.stack([s, zero], -1).transpose(0, 1).contiguous().half())

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, self.in_f).half().contiguous()
        if self.bits == 8:
            y = torch._weight_int8pack_mm(x2, self.q, self.s)
        else:
            y = torch.ops.aten._weight_int4pack_mm(x2, self.q, self.group, self.sz)
        if self.bias is not None:
            y = y + self.bias
        return y.view(*shp[:-1], self.out_f)


def quantize_model(model, bits):
    n_q = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                o, i = child.weight.shape
                if (bits == 4 and (i % 64 or o % 8)) or (bits == 8 and (o % 32 or i % 32)):
                    continue  # tiny layers (e.g. 3-d action output) stay fp16
                setattr(mod, cname, QLinear(child, bits))
                n_q += 1
    return n_q


class ViTB16(nn.Module):
    """ViT-B/16-sized vision encoder (86M params, 197 tokens, 12 blocks, d=768): the per-frame encoder
    cost a deployed VLA would add in front of any policy head; timed separately and added end-to-end."""

    def __init__(self):
        super().__init__()
        from models import Block
        self.patch = nn.Conv2d(3, 768, 16, stride=16)
        self.cls = nn.Parameter(torch.zeros(1, 1, 768))
        self.blocks = nn.ModuleList([Block(768, 12) for _ in range(12)])

    def stream_init(self, ids, window=None, mode=None):
        return {}

    def stream_step(self, st, img, prop):
        x = img.permute(0, 3, 1, 2).to(self.cls.dtype) / 255.0
        x = torch.cat([self.cls.expand(x.shape[0], 1, -1), self.patch(x).flatten(2).transpose(1, 2)], 1)
        for b in self.blocks:
            x = b(x)
        return x[:, 0]


def make(method, scale):
    if method == "vitb16":
        m = ViTB16()
        m.tok = type("T", (), {"n": 196})()
        return m, None
    if scale == "small":
        common = dict(d=128, heads=4, vocab=11, img=64, patch=8, stem=True)
        tf_layers, sp, tl, kfrac = 4, 2, 4, 4
    else:
        common = dict(d=512, heads=8, vocab=11, img=224, patch=14, stem=False)
        tf_layers, sp, tl, kfrac = 8, 4, 8, 4
    N = (common["img"] // common["patch"]) ** 2
    k = N // kfrac
    if method in ("tf_recompute", "tf_kv"):
        return TFPolicy(layers=tf_layers, **common), method.split("_")[1]
    if method == "tf_prune_kv":
        return TFPolicy(layers=tf_layers, prune_k=k, **common), "kv"
    if method == "sst_ssm":
        return SSTPolicy(spatial_layers=sp, temporal_layers=tl, k=k, **common), None
    if method == "single":  # single-frame head used to pretrain the tokenizer (no history)
        from pretrain_tokenizer import Pretrain
        return Pretrain(common["d"]) if scale == "small" else None, None
    if method.startswith("sst_ssm_k"):
        return SSTPolicy(spatial_layers=sp, temporal_layers=tl, k=int(method[9:]), **common), None
    if method == "sst_gru":  # fixed-state GRU baseline over pooled frames
        return SSTPolicy(spatial_layers=sp, temporal_layers=tl, k=k, temporal="gru", gru_layers=tl, **common), None
    if method == "sst_meanpool":  # mean of all token outputs after the full-token block, SSM over frames
        return SSTPolicy(spatial_layers=sp, temporal_layers=tl, k=N, pool="mean", **common), None
    if method == "sst_ssm_nopr":
        return SSTPolicy(spatial_layers=sp, temporal_layers=tl, k=N, **common), None
    if method == "sst_attn_kv":
        return SSTPolicy(spatial_layers=sp, temporal_layers=tl, k=k, temporal="attn", **common), "kv"
    raise ValueError(method)


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def mem(dev):
    return torch.mps.current_allocated_memory() if dev.type == "mps" else 0


def bench_one(method, scale, T, precision, dev):
    torch.manual_seed(0)
    model, mode = make(method, scale)
    params = n_params(model)
    img_sz = 224 if method == "vitb16" else model.tok.n ** 0.5 * (8 if scale == "small" else 14)
    heads = 4 if scale == "small" else 8
    S = T * model.tok.n
    if mode == "recompute" and heads * S * S * 4 > MEM_LIMIT:
        return dict(method=method, scale=scale, T=T, precision=precision, skipped="attention scores exceed memory budget",
                    est_attn_bytes=heads * S * S * 4, params=params)
    if dev.type == "mps":
        torch.mps.empty_cache()
    m0 = mem(dev)
    model = model.to(dev).eval()
    if precision in ("fp16", "int8", "int4"):
        model = model.half()
    if precision in ("int8", "int4"):
        quantize_model(model, 8 if precision == "int8" else 4)
        if dev.type == "mps":
            torch.mps.empty_cache()
    m_w = mem(dev) - m0
    peak = [0]

    def hook(*_):
        peak[0] = max(peak[0], mem(dev))

    hs = [mm.register_forward_hook(hook) for mm in model.modules()]
    ids = torch.randint(1, 11, (1, 8), device=dev)
    img = torch.randint(0, 255, (1, int(img_sz), int(img_sz), 3), dtype=torch.uint8, device=dev)
    with torch.inference_mode():
        st = model.stream_init(ids, window=T, mode=mode)
        prop = torch.zeros(1, 3, device=dev, dtype=torch.float32 if precision == "fp32" else torch.float16)
        for _ in range(T):  # fill the context window / recurrent state
            model.stream_step(st, img, prop)
        sync(dev)
        m_state = mem(dev) - m0 - m_w
        times = []
        peak[0] = 0
        for i in range(N_TIMED + 5):
            sync(dev)
            t0 = time.perf_counter()
            model.stream_step(st, img, prop)
            sync(dev)
            if i >= 5:
                times.append((time.perf_counter() - t0) * 1e3)
    for h in hs:
        h.remove()
    times.sort()
    res = dict(method=method, scale=scale, T=T, precision=precision, device=dev.type, params=params,
               ms_median=statistics.median(times), ms_p25=times[int(0.25 * len(times))],
               ms_p75=times[int(0.75 * len(times))], ms_p90=times[int(0.9 * len(times))], ms_p99=times[int(0.99 * len(times))],
               mem_weights_mb=m_w / 2**20, mem_state_mb=m_state / 2**20,
               mem_peak_mb=(peak[0] - m0) / 2**20 if dev.type == "mps" else None)
    del model, st
    return res


def main():
    out = os.path.join(ROOT, "results", "bench.json")
    results = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["method"], r["scale"], r["T"], r["precision"], r.get("device", "mps")) for r in results}
    methods = ["tf_recompute", "tf_kv", "tf_prune_kv", "sst_attn_kv", "sst_ssm_nopr", "sst_ssm"]
    jobs = [("single", "small", 10, p, "mps") for p in ["fp32", "fp16"]]
    jobs += [("vitb16", "large", 1, p, "mps") for p in ["fp32", "fp16"]]
    methods = ["tf_recompute", "tf_kv", "tf_prune_kv", "sst_attn_kv", "sst_ssm_nopr", "sst_ssm"]
    for scale in ["small", "large"]:
        for m in methods:
            for T in TS:
                if T < 10 and m not in ("tf_recompute", "tf_kv"):
                    continue  # fixed short-window baselines only for the transformer
                jobs.append((m, scale, T, "fp32", "mps"))
                jobs.append((m, scale, T, "fp16", "mps"))
        for m in ["tf_kv", "sst_ssm"]:
            for T in [10, 50, 100]:
                for p in ["int8", "int4"]:
                    jobs.append((m, scale, T, p, "mps"))
    for kk in [4, 8, 32]:  # k sweep (cost is independent of T)
        for p in ["fp32", "fp16"]:
            jobs.append((f"sst_ssm_k{kk}", "small", 10, p, "mps"))
    for m in ["tf_recompute", "tf_kv", "tf_prune_kv", "sst_attn_kv", "sst_ssm"]:
        for T in [10, 50, 100]:
            jobs.append((m, "small", T, "fp32", "cpu"))
    for job in jobs:
        if job in done:
            continue
        m, scale, T, p, d = job
        try:
            r = bench_one(m, scale, T, p, torch.device(d))
        except Exception as e:  # record failures honestly
            r = dict(method=m, scale=scale, T=T, precision=p, device=d, error=repr(e)[:300])
        r["device"] = d
        results.append(r)
        print(json.dumps(r), flush=True)
        json.dump(results, open(out, "w"), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
