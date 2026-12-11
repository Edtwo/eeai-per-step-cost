"""Repeated-session latency benchmark for the configurations the paper's claims rest on.

Each session times every configuration once (300 steps after warm-up, sessions interleaved so that
slow drifts in machine state affect all configurations alike). Writes ../results/bench_sessions.json
with per-session median/p99 and the across-session mean and std of the medians.
"""
import json
import os
import statistics
import subprocess
import sys

import torch

import bench

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "bench_sessions.json")
SESSIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
EXTRA = len(sys.argv) > 2 and sys.argv[2] in ("extra", "r3")
R3 = len(sys.argv) > 2 and sys.argv[2] == "r3"  # second batch: remaining Table-4 cells, merged into OUT
CONFIGS = [  # (method, scale, T, precision)
    ("vitb16", "large", 1, "fp16"),
    ("tf_kv", "large", 1, "fp16"), ("tf_kv", "large", 2, "fp16"), ("tf_kv", "large", 10, "fp16"),
    ("tf_kv", "large", 50, "fp16"), ("tf_kv", "large", 100, "fp16"), ("tf_recompute", "large", 10, "fp16"),
    ("tf_prune_kv", "large", 100, "fp16"),
    ("sst_attn_kv", "large", 10, "fp16"), ("sst_attn_kv", "large", 100, "fp16"),
    ("sst_ssm", "large", 10, "fp16"), ("sst_ssm", "large", 50, "fp16"), ("sst_ssm", "large", 100, "fp16"),
    ("sst_ssm_nopr", "large", 100, "fp16"),
    ("tf_kv", "large", 10, "int8"), ("tf_kv", "large", 100, "int8"), ("sst_ssm", "large", 100, "int8"),
    ("tf_kv", "small", 10, "fp32"), ("tf_kv", "small", 100, "fp32"), ("tf_recompute", "small", 100, "fp32"),
    ("sst_attn_kv", "small", 32, "fp32"), ("tf_kv", "small", 32, "fp32"), ("sst_ssm", "small", 32, "fp32"),
    ("sst_ssm", "small", 100, "fp32"), ("sst_attn_kv", "small", 10, "fp32"), ("tf_prune_kv", "small", 32, "fp32"),
    ("single", "small", 10, "fp32"),
]


R3_CONFIGS = [
    ("sst_gru", "small", 32, "fp32"), ("sst_meanpool", "small", 32, "fp32"),
    ("sst_gru", "large", 10, "fp16"), ("sst_gru", "large", 50, "fp16"), ("sst_gru", "large", 100, "fp16"),
    ("sst_meanpool", "large", 10, "fp16"), ("sst_meanpool", "large", 100, "fp16"),
    ("sst_ssm", "large", 100, "fp16"), ("tf_kv", "large", 10, "fp16"), ("tf_kv", "large", 100, "fp16"),  # anchors
]
EXTRA_CONFIGS = [
    ("tf_prune_kv", "large", 10, "fp16"), ("tf_prune_kv", "large", 50, "fp16"),
    ("sst_attn_kv", "large", 50, "fp16"), ("sst_ssm_nopr", "large", 10, "fp16"), ("sst_ssm_nopr", "large", 50, "fp16"),
    ("tf_kv", "large", 50, "int8"), ("sst_ssm", "large", 10, "int8"), ("sst_ssm", "large", 50, "int8"),
    ("tf_kv", "large", 10, "int4"), ("tf_kv", "large", 50, "int4"), ("tf_kv", "large", 100, "int4"),
    ("sst_ssm", "large", 10, "int4"), ("sst_ssm", "large", 50, "int4"), ("sst_ssm", "large", 100, "int4"),
    ("sst_ssm", "large", 100, "fp16"), ("tf_kv", "large", 10, "fp16"), ("tf_kv", "large", 100, "fp16"),  # anchors
]
ANCHORS = {("sst_ssm", 100, "fp16"), ("tf_kv", 10, "fp16"), ("tf_kv", 100, "fp16")}


def load_avg():
    return float(subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout.split()[1])


def main():
    bench.N_TIMED = 300
    dev = torch.device("mps")
    configs = R3_CONFIGS if R3 else (EXTRA_CONFIGS if EXTRA else CONFIGS)
    runs = {f"{m}|{s}|{T}|{p}": [] for m, s, T, p in configs}
    loads = []
    for sess in range(SESSIONS):
        for m, s, T, p in configs:
            loads.append(load_avg())
            r = bench.bench_one(m, s, T, p, dev)
            runs[f"{m}|{s}|{T}|{p}"].append(dict(median=r["ms_median"], p99=r["ms_p99"], state_mb=r["mem_state_mb"]))
            print(sess, m, s, T, p, round(r["ms_median"], 2), round(r["ms_p99"], 2), flush=True)
    out = []
    for key, rs in runs.items():
        m, s, T, p = key.split("|")
        meds = [r["median"] for r in rs]
        out.append(dict(method=m, scale=s, T=int(T), precision=p, sessions=len(rs), ms_mean=statistics.mean(meds),
                        ms_sd=statistics.stdev(meds) if len(meds) > 1 else 0.0, ms_p99_max=max(r["p99"] for r in rs),
                        state_mb=rs[0]["state_mb"], per_session=rs))
    if EXTRA:
        prev = json.load(open(OUT))
        keys = {(r["method"], r["scale"], r["T"], r["precision"]) for r in out}
        is_anchor = lambda r: (r["method"], r["T"], r["precision"]) in ANCHORS
        prev["extra_batch_anchors"] = [r for r in out if is_anchor(r)]
        prev["results"] = [r for r in prev["results"] if (r["method"], r["scale"], r["T"], r["precision"]) not in keys
                           or is_anchor(r)]
        prev["results"] += [r for r in out if not is_anchor(r)]
        prev["load_avg_max"] = max(prev["load_avg_max"], max(loads))
        prev["load_avg_min"] = min(prev["load_avg_min"], min(loads))
        json.dump(prev, open(OUT, "w"), indent=1)
        return
    json.dump(dict(results=out, load_avg_min=min(loads), load_avg_max=max(loads), timed_steps=bench.N_TIMED),
              open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
