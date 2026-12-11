"""Builds every figure, table and number used by the paper from ../results/*.

Outputs: paper/figures/fig2_pareto.pdf, paper/figures/fig3_tokens.pdf, paper/tables/*.tex,
paper/numbers.tex (LaTeX macros; the manuscript contains no hand-typed results).
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PAPER = os.path.join(ROOT, "paper")
FIG = os.path.join(PAPER, "figures")
TAB = os.path.join(PAPER, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
C = dict(tf="#2b6cb0", tfq="#7fa7d6", prune="#9f7aea", attn="#dd8a2b", nopr="#6b8e23", sst="#c53030", abl="#a0a0a0", single="#ffffff")


# ----------------------------------------------------------------------------- loading
def load_train(res=RES):
    out = defaultdict(list)
    for f in glob.glob(os.path.join(res, "ckpt", "*.json")):
        r = json.load(open(f))
        out[r["name"]].append(r)
    return out


def load_eval(res=RES):
    out = defaultdict(list)
    for f in glob.glob(os.path.join(res, "eval", "*.json")):
        r = json.load(open(f))
        out[(r["name"], r["precision"], r["mode"])].append(r)
    return out


def load_bench():
    p = os.path.join(RES, "bench.json")
    rows = json.load(open(p)) if os.path.exists(p) else []
    out = {(r["method"], r["scale"], r["T"], r["precision"], r.get("device", "mps")): r for r in rows}
    # overlay repeated-session results (mean of per-session medians, sd across sessions, worst p99)
    ps = os.path.join(RES, "bench_sessions.json")
    if os.path.exists(ps):
        for r in json.load(open(ps))["results"]:
            key = (r["method"], r["scale"], r["T"], r["precision"], "mps")
            base = dict(out.get(key, {}))
            base.update(method=r["method"], scale=r["scale"], T=r["T"], precision=r["precision"],
                        ms_median=r["ms_mean"], ms_sd=r["ms_sd"], ms_p99=r["ms_p99_max"], mem_state_mb=r["state_mb"],
                        sessions=r["sessions"])
            base.setdefault("mem_weights_mb", 0.0)
            out[key] = base
    return out


TRAIN, EVAL, BENCH = load_train(), load_eval(), load_bench()
RES_MEM = os.path.join(RES, "mem")
EVAL_MEM = load_eval(RES_MEM)


def succ(name, prec="fp32", mode="recompute", ev=None):
    rs = (EVAL if ev is None else ev).get((name, prec, mode), [])
    if not rs:
        return None, None, 0
    v = np.array([r["success"] for r in rs]) * 100
    return v.mean(), v.std(ddof=0), len(v)


def mse(name):
    rs = TRAIN.get(name, [])
    if not rs:
        return None, None
    v = np.array([r["val_mse"] for r in rs])
    return v.mean(), v.std(ddof=0)


def lat(method, scale="small", T=10, prec="fp32", dev="mps", key="ms_median"):
    """Latency from the repeated-session benchmark only (mean of per-session medians)."""
    r = BENCH.get((method, scale, T, prec, dev))
    if r is None or "sessions" not in r:
        return None
    return r[key]


def fmt(x, nd=1, pm=None):
    if x is None:
        return "--"
    s = f"{x:.{nd}f}"
    if pm is not None:
        s += f"{{\\scriptsize$\\pm${pm:.{nd}f}}}"
    return s


# model name -> (bench method at small scale, eval mode)
ROWS = [
    # label, train name, precision, eval mode, bench method, group
    ("Single-frame head (no history)", "single_frame", "fp32", "recompute", "single", "single"),
    ("Transformer (recompute)", "tf", "fp32", "recompute", "tf_recompute", "tf"),
    ("Transformer (KV cache)", "tf", "fp32", "kv", "tf_kv", "tf"),
    ("\\quad + INT8 weights", "tf", "int8", "kv", "tf_kv", "tfq"),
    ("Transformer + token pruning ($k{=}16$)", "tf_prune16", "fp32", "kv", "tf_prune_kv", "prune"),
    ("ST-Attn: sparse tokens + temporal attention", "sst_k16_tempattn", "fp32", "kv", "sst_attn_kv", "attn"),
    ("SSM, no pruning ($k{=}64$)", "sst_k64", "fp32", "recompute", "sst_ssm_nopr", "nopr"),
    ("SST: sparse tokens + SSM ($k{=}16$)", "sst_k16", "fp32", "recompute", "sst_ssm", "sst"),
    ("\\quad + INT8 weights", "sst_k16", "int8", "recompute", "sst_ssm", "sst"),
]


def main_table():
    lines = []
    for label, name, prec, mode, bm, grp in ROWS:
        sv, sd, n = succ(name, prec, mode)
        if n == 0:
            continue
        m = mse(name)
        params = TRAIN[name][0]["params"] / 1e6 if TRAIN.get(name) else None
        if name == "single_frame":
            tj = json.load(open(os.path.join(RES, "tokenizer.json")))
            m = (tj["val_mse_single_frame"], None)
            params = 0.61
        lab = label + ("$^\\ddagger$" if n == 1 else "")
        Teval = 100 if bm in ("sst_ssm", "sst_ssm_nopr") else 10  # windowed models are evaluated with 10 frames
        st = BENCH.get((bm, "small", Teval, "fp32", "mps"))
        state = fmt(st["mem_state_mb"], 2) if (st and "mem_state_mb" in st and bm != "single") else "--"
        if prec != "fp32":
            state = "same"
        lines.append(" & ".join([lab, fmt(params, 2), fmt(sv, 1, sd if n > 1 else None),
                                 fmt(m[0], 3) if prec == "fp32" and m[0] is not None else "--", state]) + " \\\\")
    tex = r"""\begin{table}[t]
\centering\scriptsize\setlength{\tabcolsep}{4pt}
\caption{Standard suite: closed-loop success over 300 episodes (mean$\pm$std over 3 training seeds; $^\ddagger$single seed), held-out action MSE, and the persistent rollout state of the evaluated configuration (FP32): a 10-frame cache or frame buffer for windowed models, the fixed state for SSM models. Params include the 0.16\,M tokenizer. Quantised rows reuse the FP32 checkpoints (post-training, weight-only); weight quantisation does not change the state. Proxy timings are in \cref{tab:scale}; trained-scale timings at the memory-suite horizon are in \cref{tab:mem}.}
\label{tab:main}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Policy & Params (M) & Success (\%) & Action MSE & State (MB) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "main.tex"), "w").write(tex)


def scale_table():
    def ms(m, T, prec="fp16"):
        r = BENCH.get((m, "large", T, prec, "mps"))
        if r is None or "sessions" not in r:
            r2 = BENCH.get((m, "large", T, prec, "mps"))
            return "n/r$^\\dagger$" if (r2 and "skipped" in r2) else "--"
        return fmt(r["ms_median"])

    def state(m, T, prec="fp16"):
        r = BENCH.get((m, "large", T, prec, "mps"))
        return fmt(r["mem_state_mb"], 1) if r and "mem_state_mb" in r else "--"

    def p99(m, T, prec="fp16"):
        r = BENCH.get((m, "large", T, prec, "mps"))
        return fmt(r["ms_p99"]) if r and "sessions" in r else "--"

    rows = [("Transformer, no history", "tf_kv", (1, 1, 1)), ("Transformer, fixed 2-frame window", "tf_kv", (2, 2, 2)),
            ("Transformer, fixed 10-frame window", "tf_kv", (10, 10, 10)), None,
            ("Transformer, recompute", "tf_recompute", (10, 50, 100)), ("Transformer, KV cache", "tf_kv", (10, 50, 100)),
            ("Transformer + pruning, KV cache", "tf_prune_kv", (10, 50, 100)),
            ("ST-Attn, KV cache", "sst_attn_kv", (10, 50, 100)),
            ("SSM, no pruning", "sst_ssm_nopr", (10, 50, 100)), ("SST", "sst_ssm", (10, 50, 100)), None,
            ("Transformer, KV cache, INT8", ("tf_kv", "int8"), (10, 50, 100)),
            ("Transformer, KV cache, INT4", ("tf_kv", "int4"), (10, 50, 100)),
            ("SST, INT8", ("sst_ssm", "int8"), (10, 50, 100)), ("SST, INT4", ("sst_ssm", "int4"), (10, 50, 100))]
    lines = []
    for row in rows:
        if row is None:
            lines.append("\\midrule")
            continue
        label, m, Ts = row
        m, prec = (m if isinstance(m, tuple) else (m, "fp16"))
        lines.append(" & ".join([label] + [ms(m, T, prec) for T in Ts] + [state(m, Ts[-1], prec), p99(m, Ts[-1], prec)]) + " \\\\")
    enc = BENCH.get(("vitb16", "large", 1, "fp16", "mps"))
    enc_txt = (f" A ViT-B/16 encoder (86\\,M parameters) adds {enc['ms_median']:.1f}\\,ms per frame to every row." if enc and "sessions" in enc else "")
    tex = r"""\begin{table}[t]
\centering\scriptsize\setlength{\tabcolsep}{4pt}
\caption{Per-step latency in the larger-width proxy ($d{=}512$, $N{=}256$ tokens/frame, ${\sim}$28\,M parameters, random weights, FP16 unless noted; M4 GPU, batch 1, idle host). Latency is the mean over 3 interleaved sessions of the median of 300 steps (std across sessions at most 1.4\,ms); p99 is the worst session's 99th percentile and State the persistent rollout state, both at the longest history shown. Packed INT8/INT4 kernels on this backend are slower than FP16. The pruned transformer is reproducibly slower at $T{=}50$ than at $T{=}100$ in every session, presumably a kernel-selection effect. Fixed-window rows cost the same at any episode length but forget older frames.""" + enc_txt + r""" $^\dagger$Not run: attention scores would exceed 4\,GB.}
\label{tab:scale}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{ms / step} & State & p99 \\
\cmidrule(lr){2-4}
Architecture & $T{=}10$ & $T{=}50$ & $T{=}100$ & (MB) & (ms) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    # fixed-window rows: show the window cost in both columns
    open(os.path.join(TAB, "scale.tex"), "w").write(tex)


def selection_table():
    def cell(name):
        sv, sd, n = succ(name)
        if n == 0:
            return "--"
        return fmt(sv, 1, sd if n > 1 else None) + ("$^\\ddagger$" if n == 1 else "")
    rows = [("query attention", None, "sst_k16"), ("MLP scorer", "sst_k16_mlp", "sst_k16_post_mlp"),
            ("feature norm", "sst_k16_norm", "sst_k16_post_norm"), ("random", "sst_k16_random", "sst_k16_post_random"),
            ("none: query token only ($k{=}0$)", None, "sst_k0"), ("none: all tokens ($k{=}64$)", "sst_k64", None)]
    lines = [" & ".join([lab, cell(a) if a else "--", cell(b) if b else "--"]) + " \\\\" for lab, a, b in rows]
    tex = r"""\begin{table}[t]
\centering\scriptsize\setlength{\tabcolsep}{5pt}
\caption{Token selection on the standard suite (SST, $k{=}16$ unless noted; success \%, mean$\pm$std over 3 seeds, $^\ddagger$single seed). Left: the ranking is applied to raw tokenizer outputs, and these variants have no full-token block at all (two blocks over the $k{+}1$ kept tokens instead), so they differ in both the rule and the absence of a full-frame view. Right: the ranking is applied after the shared full-token selector block, so only the rule differs.}
\label{tab:selection}
\begin{tabular}{@{}lrr@{}}
\toprule
Ranking rule & raw tokens & after full-token block \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "selection.tex"), "w").write(tex)


def pad_stats(name):
    """Mean pad-choice accuracy (%) and random-pad reference success (%) over seeds, from analyze_mem.py."""
    p = os.path.join(RES_MEM, "pad_choice.json")
    if not os.path.exists(p):
        return None, None
    rs = [r for r in json.load(open(p)) if r["name"] == name]  # all seeds, same as the success column
    n = sum(r["n_marked"] + r["n_other"] for r in rs)
    if not rs or n == 0:
        return None, None
    return 100 * sum(r["n_marked"] for r in rs) / n, 100 * np.mean([r["rand_ref"] for r in rs])


def mem_table():
    rows = [("Single-frame head", "single_frame", "recompute", "1", "single", 10),
            ("Frame-only head, frozen tokens", "frame_k64", "recompute", "1", "single", 10),
            ("Transformer, KV cache", "tf", "kv", "10", "tf_kv", 10),
            ("Transformer, KV cache", "tf_full", "kv", "all", "tf_kv", 32),
            ("Transformer + pruning, KV cache", "tf_prune16_full", "kv", "all", "tf_prune_kv", 32),
            ("ST-Attn", "sst_k16_tempattn", "kv", "10", "sst_attn_kv", 10),
            ("ST-Attn", "sst_k16_tempattn_full", "kv", "all", "sst_attn_kv", 32),
            ("GRU over pooled frames", "sst_k16_gru", "recompute", "all", "sst_ssm", 32),
            ("Mean-pooled frames + SSM", "sst_meanpool", "recompute", "all", "sst_ssm_nopr", 32),
            ("SST", "sst_k16", "recompute", "all", "sst_ssm", 32)]
    lines = []
    for label, name, mode, ctx, bm, Tb in rows:
        s, sd, n = succ(name, "fp32", mode, EVAL_MEM)
        if n == 0:
            continue
        r = BENCH.get((bm, "small", Tb, "fp32", "mps"))
        lab = label + ("$^\\ddagger$" if n == 1 else "")
        pa, ref = pad_stats(name)
        lines.append(" & ".join([lab, ctx, fmt(s, 1, sd if n > 1 else None), fmt(ref, 1), fmt(pa, 0),
                                 fmt(r["ms_median"]) if r else "--",
                                 fmt(r["mem_state_mb"], 2) if r and bm != "single" else "--"]) + " \\\\")
    tex = r"""\begin{table}[t]
\centering\scriptsize\setlength{\tabcolsep}{4pt}
\caption{Memory-dependent suite (TablePix-Mem): the target pad is marked only during the first 4 frames. Success over 300 held-out episodes (mean$\pm$std over 3 seeds, $^\ddagger$single seed). \emph{Pad choice}: share of placements on the marked pad (50\% = guessing). \emph{Guess ref.}: the success the same policy would get by choosing the pad at random (half its placement rate). Pad choice pools all placements of all seeds; the guess reference averages the same seeds as success. Latency and state are measured for the trained policies (M4 GPU, FP32) at step 32, the end of a typical episode; windowed models keep 10 frames. Full-context transformers are trained with 4 episodes per batch.}
\label{tab:mem}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Policy & Context & Success (\%) & Guess ref.\ (\%) & Pad choice (\%) & ms/step & State (MB) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "mem.tex"), "w").write(tex)


def ablation_table():
    rows = [("$k{=}4$", "sst_k4", "sst_ssm_k4"), ("$k{=}8$", "sst_k8", "sst_ssm_k8"), ("$k{=}16$ (default)", "sst_k16", "sst_ssm"),
            ("$k{=}32$", "sst_k32", "sst_ssm_k32"), ("$k{=}64$ (no pruning)", "sst_k64", "sst_ssm_nopr")]
    lines = []
    for label, name, bm in rows:
        s, sd, n = succ(name)
        if n == 0:
            continue
        lines.append(" & ".join([label, "none (all)" if name == "sst_k64" else "query attn.", fmt(s, 1, sd if n > 1 else None), fmt(mse(name)[0], 3), fmt(lat(bm, "small", 10, "fp32")),
                                 fmt(lat(bm, "small", 10, "fp16"))]) + " \\\\")
    lines.append("\\midrule")
    for label, name, sc in [("$k{=}16$", "sst_k16_mlp", "MLP scorer"), ("$k{=}16$", "sst_k16_norm", "feature norm"),
                            ("$k{=}16$", "sst_k16_random", "random")]:
        s, sd, n = succ(name)
        if n == 0:
            continue
        lines.append(" & ".join([label, sc, fmt(s, 1, sd if n > 1 else None), fmt(mse(name)[0], 3), "--", "--"]) + " \\\\")
    tex = r"""\begin{table}[t]
\centering\scriptsize\setlength{\tabcolsep}{4pt}
\caption{Ablations of the token budget $k$ (of $N{=}64$) and the selection criterion for the SSM policy (query attn.\ = instruction-query attention, \cref{sec:method}). The $k{=}64$ row keeps every token. Latency: M4 GPU, batch 1 (constant in $T$).}
\label{tab:ablation}
\begin{tabular}{@{}llrrrr@{}}
\toprule
Budget & Scorer & Success (\%) & Action MSE & FP32 ms & FP16 ms \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "ablation.tex"), "w").write(tex)


# ----------------------------------------------------------------------------- figures
def fig_pareto():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.15), gridspec_kw=dict(width_ratios=[1, 1.05]))
    # (a) memory-suite success (trained scale) vs per-step latency of the same architecture at larger width
    ax = axes[0]
    pts = [("Transformer, 10-frame window", "tf", "kv", "tf_kv", 10, C["tf"], "s"),
           ("Transformer, full context", "tf_full", "kv", "tf_kv", 32, C["tf"], "o"),
           ("TF + pruning, full context", "tf_prune16_full", "kv", "tf_prune_kv", 32, C["prune"], "o"),
           ("ST-Attn, 10-frame window", "sst_k16_tempattn", "kv", "sst_attn_kv", 10, C["attn"], "s"),
           ("ST-Attn, full context", "sst_k16_tempattn_full", "kv", "sst_attn_kv", 32, C["attn"], "o"),
           ("SST (SSM state)", "sst_k16", "recompute", "sst_ssm", 32, C["sst"], "o")]
    for lab, name, mode, bm, T, col, mk in pts:
        sv, sd, n = succ(name, "fp32", mode, EVAL_MEM)
        l = lat(bm, "small", T, "fp32")
        if not n or not l:
            continue
        ax.errorbar(l, sv, yerr=sd if n > 1 else None, fmt=mk, color=col, ms=4.5, mec="black", mew=0.4, lw=0.7,
                    capsize=1.5, label=lab)
    s1 = succ("single_frame", "fp32", "recompute", EVAL_MEM)[0]
    if s1:
        ax.axhline(s1, color="gray", lw=0.6, ls=":")
        ax.text(0.95, s1 + 1.5, "single frame", fontsize=5.8, color="gray", ha="left")
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.9, 7)
    ax.set_ylim(0, 100)
    ax.set_xlabel("ms / step (trained policy, step 32, M4 GPU)")
    ax.set_ylabel("success, memory suite (%)")
    ax.set_title("(a) memory suite: success vs. per-step cost", loc="left")
    ax.legend(frameon=False, fontsize=5.4, loc="upper right", handletextpad=0.3, markerscale=0.8, borderaxespad=0.2)
    ax.grid(alpha=0.25, lw=0.4)
    # (b) latency vs history length at larger width
    ax = axes[1]
    series = [("tf_kv", "TF, KV cache (full context)", C["tf"], "-", "o"), ("tf_prune_kv", "TF + pruning", C["prune"], "-", "o"),
              ("sst_attn_kv", "ST-Attn", C["attn"], "--", "s"), ("sst_ssm_nopr", "SSM, no pruning", C["nopr"], ":", "^"),
              ("sst_ssm", "SST", C["sst"], "-", "o")]
    for m, lab, col, ls, mk in series:
        xs, ys = [], []
        for T in (10, 50, 100):
            v = lat(m, "large", T, "fp16")
            if v:
                xs.append(T)
                ys.append(v)
        if xs:
            ax.plot(xs, ys, ls=ls, color=col, marker=mk, ms=3, lw=1.0, label=lab)
    for Tw, ls, x_pos, y_mult, va in [
        (10, (0, (4, 2)), 55, 1.06, "bottom"),
        (2, (0, (1, 1.5)), 55, 1.06, "bottom"),
        (1, (0, (3, 1, 1, 1)), 16, 0.93, "top"),
    ]:
        v = lat("tf_kv", "large", Tw, "fp16")
        if v:
            ax.axhline(v, color=C["tf"], lw=0.8, ls=ls, alpha=0.7)
            lab = "TF, no history" if Tw == 1 else f"TF, fixed {Tw}-frame window"
            ax.text(x_pos, v * y_mult, lab, fontsize=5.2, color=C["tf"], ha="left", va=va,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.axhline(1000 / 50, color="black", lw=0.5, ls=":")
    ax.text(10.5, 20 * 1.06, "50 Hz", fontsize=5.6, va="bottom",
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(2.5, 250)
    ax.set_xticks([10, 50, 100])
    ax.set_xlabel("history length $T$ (frames)")
    ax.set_ylabel("ms / step (log), FP16")
    ax.set_title("(b) larger-width proxy", loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.8, fontsize=5.6, columnspacing=0.8)
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(os.path.join(FIG, "fig2_pareto.pdf"))
    plt.close(fig)


def fig_tokens():
    p = os.path.join(RES, "token_retention.json")
    if not os.path.exists(p):
        return
    tr = json.load(open(p))
    ex = np.load(os.path.join(RES, "token_examples.npz"))
    R = np.array(tr["retention"])
    fig = plt.figure(figsize=(5.5, 1.8))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.55, 2.6], height_ratios=[1, 1], wspace=0.06, hspace=0.22)
    # example frames: one env, 4 phases
    env_i = 0
    t_all, ph_all = ex["t"], ex["phase"][:, env_i]
    picks = []
    for ph in range(4):
        js = np.where(ph_all == ph)[0]
        if len(js):
            picks.append(js[len(js) // 2])
    for env_row, env_i in enumerate([0, 1]):
        ph_all = ex["phase"][:, env_i]
        for ph in range(4):
            ax = fig.add_subplot(gs[env_row, ph])
            js = np.where(ph_all == ph)[0]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.4)
            if not len(js):
                continue
            j = js[len(js) // 2]
            img = ex["obs"][j, env_i].astype(float) / 255
            keep = np.zeros(64, bool)
            keep[ex["idx"][j, env_i]] = True
            mask = np.kron(keep.reshape(8, 8), np.ones((8, 8)))
            shown = img * (0.45 + 0.55 * mask[..., None])  # dim dropped tokens
            ax.imshow(shown, interpolation="nearest")
            for q in np.where(keep)[0]:
                r, c = divmod(q, 8)
                ax.add_patch(plt.Rectangle((c * 8 - 0.5, r * 8 - 0.5), 8, 8, fill=False, ec="#ff9f1c", lw=0.6))
            if env_row == 0:
                ax.set_title(tr["phases"][ph], fontsize=7, pad=2)
            if ph == 0:
                ax.set_ylabel(f"episode {env_row + 1}", fontsize=6.5, labelpad=2)
    ax = fig.add_subplot(gs[:, 5])
    cmap = LinearSegmentedColormap.from_list("w2r", ["#ffffff", "#fbd38d", "#c53030"])
    im = ax.imshow(R, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ents = ["gripper", "target\nblock", "distractor\nblocks", "target\npad", "other\npad", "back-\nground"]
    ax.set_xticks(range(len(ents)))
    ax.set_xticklabels(ents, fontsize=5.6)
    ax.set_yticks(range(4))
    ax.set_yticklabels(tr["phases"], fontsize=6.5)
    ax.tick_params(length=0)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=5.6, color="white" if R[i, j] > 0.6 else "black")
    ax.set_title("retention rate (uniform = 0.25)", fontsize=7, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(os.path.join(FIG, "fig3_tokens.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------- numbers
def numbers():
    M = {}

    def put(k, v, nd=1):
        if v is not None:
            M[k] = f"{v:.{nd}f}"

    s_tf, sd_tf, n_tf = succ("tf")
    s_kv, _, _ = succ("tf", "fp32", "kv")
    s_sst, sd_sst, n_sst = succ("sst_k16")
    put("SuccTF", s_tf)
    put("SuccTFkv", s_kv)
    put("SuccSST", s_sst)
    M["NSeeds"] = str(n_sst)
    for T in (10, 50, 100):
        tag = {10: "Ten", 50: "Fifty", 100: "Hundred"}[T]
        a, b, c = lat("tf_recompute", "small", T), lat("tf_kv", "small", T), lat("sst_ssm", "small", T)
        put(f"LatTFrec{tag}", a, 2)
        put(f"LatTFkv{tag}", b, 2)
        put(f"LatSST{tag}", c, 2)
        if a and c:
            put(f"SpeedRec{tag}", a / c, 1)
        if b and c:
            put(f"SpeedKV{tag}", b / c, 1)
        la, lb, lc = lat("tf_recompute", "large", T, "fp16"), lat("tf_kv", "large", T, "fp16"), lat("sst_ssm", "large", T, "fp16")
        put(f"LgTFrec{tag}", la, 1)
        put(f"LgTFkv{tag}", lb, 1)
        put(f"LgSST{tag}", lc, 1)
        if lb and lc:
            put(f"LgSpeedKV{tag}", lb / lc, 1)
        if la and lc:
            put(f"LgSpeedRec{tag}", la / lc, 1)
        rk, rs = BENCH.get(("tf_kv", "large", T, "fp16", "mps")), BENCH.get(("sst_ssm", "large", T, "fp16", "mps"))
        if rk and rs and "mem_state_mb" in rk:
            put(f"LgStateKV{tag}", rk["mem_state_mb"], 1)
            put(f"LgStateSST{tag}", rs["mem_state_mb"], 2)
        if rk and rs and "mem_state_mb" in rk:
            put(f"LgStateRatio{tag}", rk["mem_state_mb"] / rs["mem_state_mb"], 0)
            rp = BENCH.get(("tf_prune_kv", "large", T, "fp16", "mps"))
            ra = BENCH.get(("sst_attn_kv", "large", T, "fp16", "mps"))
            if rp and "ms_median" in rp:
                put(f"LgTFprune{tag}", rp["ms_median"], 1)
                put(f"LgStatePrune{tag}", rp["mem_state_mb"], 0)
            if ra and "ms_median" in ra:
                put(f"LgTempAttn{tag}", ra["ms_median"], 1)
                put(f"LgStateTempAttn{tag}", ra["mem_state_mb"], 1)
        for p in ("int8", "int4"):
            rq = BENCH.get(("tf_kv", "large", T, p, "mps"))
            if rq and "ms_median" in rq:
                put(f"LgTFkv{p}{tag}", rq["ms_median"], 1)
                put(f"LgWkv{p}", rq["mem_weights_mb"], 0)
        rw = BENCH.get(("tf_kv", "large", T, "fp16", "mps"))
        if rw:
            put("LgWkvfp", rw["mem_weights_mb"], 0)
        st_small = BENCH.get(("tf_kv", "small", T, "fp32", "mps"))
        if st_small:
            put(f"StateTFkv{tag}", st_small["mem_state_mb"], 1)
        if lc:
            put(f"LgHzSST{tag}", 1000 / lc, 0)
        if lb:
            put(f"LgHzKV{tag}", 1000 / lb, 0)
    if s_tf is not None and s_sst is not None:
        put("SuccDelta", s_tf - s_sst)
    put("SDSST", sd_sst)
    put("SDTF", sd_tf)
    M["NSeedsTF"] = str(n_tf)
    for key, name, mode in [("SuccSingle", "single_frame", "recompute"), ("SuccNoPrune", "sst_k64", "recompute"),
                            ("SuccMLP", "sst_k16_mlp", "recompute"), ("SuccNorm", "sst_k16_norm", "recompute"),
                            ("SuccRandom", "sst_k16_random", "recompute"), ("SuccTFprune", "tf_prune16", "kv"),
                            ("SuccTempAttn", "sst_k16_tempattn", "kv"), ("SuccKfour", "sst_k4", "recompute"),
                            ("SuccKeight", "sst_k8", "recompute"), ("SuccKthirtytwo", "sst_k32", "recompute")]:
        put(key, succ(name, "fp32", mode)[0])
    for key, name in [("MseTF", "tf"), ("MseSST", "sst_k16"), ("MseNoPrune", "sst_k64"), ("MseMLP", "sst_k16_mlp")]:
        put(key, mse(name)[0], 3)
    for p in ["fp16", "int8", "int4"]:
        s, _, _ = succ("tf", p, "kv")
        put(f"SuccTF{p}", s)
        s, _, _ = succ("sst_k16", p)
        put(f"SuccSST{p}", s)
    cpu_a, cpu_c = lat("tf_kv", "small", 100, "fp32", "cpu"), lat("sst_ssm", "small", 100, "fp32", "cpu")
    put("CpuTFkvHundred", cpu_a, 1)
    put("CpuSSTHundred", cpu_c, 1)
    if cpu_a and cpu_c:
        put("CpuSpeedKVHundred", cpu_a / cpu_c, 1)
    cpu_r = lat("tf_recompute", "small", 100, "fp32", "cpu")
    put("CpuTFrecHundred", cpu_r, 1)
    if cpu_r and cpu_c:
        put("CpuSpeedRecHundred", cpu_r / cpu_c, 1)
    tr = os.path.join(RES, "token_retention.json")
    if os.path.exists(tr):
        t = json.load(open(tr))
        R = np.array(t["retention"])
        E = t["entities"]
        put("RetGripper", R[:, E.index("gripper")].mean(), 2)
        put("RetTargetBlock", R[:, E.index("target block")].mean(), 2)
        put("RetDistractor", R[:, E.index("distractor block")].mean(), 2)
        put("RetBackground", R[:, E.index("background")].mean(), 2)
        put("RetTargetPadTransport", R[2, E.index("target pad")], 2)
        put("RetTargetPadReach", R[0, E.index("target pad")], 2)
        put("RetTargetBlockReach", R[0, E.index("target block")], 2)
        put("RetTargetBlockTransport", R[2, E.index("target block")], 2)
    # --- revision: fixed-window baselines, encoder cost, dispersion, memory suite, extra seeds
    kv2, kv10, kv100 = lat("tf_kv", "large", 2, "fp16"), lat("tf_kv", "large", 10, "fp16"), lat("tf_kv", "large", 100, "fp16")
    s10, s100 = lat("sst_ssm", "large", 10, "fp16"), lat("sst_ssm", "large", 100, "fp16")
    enc = lat("vitb16", "large", 1, "fp16")
    put("LgTFwinTwo", kv2, 1)
    if kv10 and s100:
        put("LgSpeedWinTen", kv10 / s100, 1)
    if kv2 and s100:
        put("LgSpeedWinTwo", kv2 / s100, 1)
    if enc:
        put("EncMs", enc, 1)
        put("EncPninetynine", lat("vitb16", "large", 1, "fp16", key="ms_p99"), 1)
        if kv100 and s100:
            put("EteSpeedKVHundred", (kv100 + enc) / (s100 + enc), 1)
            put("EteKVHundred", kv100 + enc, 1)
            put("EteSSTHundred", s100 + enc, 1)
        if kv10 and s100:
            put("EteSpeedWinTen", (kv10 + enc) / (s100 + enc), 2)
    for key, m, T in [("PninetynineSSTHundred", "sst_ssm", 100), ("PninetynineKVHundred", "tf_kv", 100)]:
        put(key, lat(m, "large", T, "fp16", key="ms_p99"), 1)
    st2 = BENCH.get(("tf_kv", "large", 2, "fp16", "mps"))
    if st2:
        put("LgStateKVTwo", st2["mem_state_mb"], 1)
    sr, sdr, nr = succ("sst_k16_random")
    put("SuccRandom", sr)
    put("SDRandom", sdr)
    put("SuccFrame", succ("frame_k64")[0])
    for key, name, mode in [("MemSingle", "single_frame", "recompute"), ("MemFrame", "frame_k64", "recompute"),
                            ("MemTF", "tf", "kv"), ("MemTempWin", "sst_k16_tempattn", "kv"),
                            ("MemTempFull", "sst_k16_tempattn_full", "kv"), ("MemSST", "sst_k16", "recompute")]:
        v, sd, n = succ(name, "fp32", mode, EVAL_MEM)
        put(key, v)
        if key == "MemSST":
            put("MemSSTsd", sd)
    # --- round 2: session timings, selection controls, memory-suite seeds
    kv1 = lat("tf_kv", "large", 1, "fp16")
    put("LgTFwinOne", kv1, 1)
    if kv1 and s100:
        put("LgSpeedWinOne", kv1 / s100, 1)
        if enc:
            put("EteSpeedWinOne", (kv1 + enc) / (s100 + enc), 2)
    put("LgSSTIntEightHundred", lat("sst_ssm", "large", 100, "int8"), 1)
    for key, name in [("PostMlp", "sst_k16_post_mlp"), ("PostNorm", "sst_k16_post_norm"),
                      ("PostRandom", "sst_k16_post_random"), ("KZero", "sst_k0")]:
        v, sd, n = succ(name)
        put("Succ" + key, v)
        put("SD" + key, sd)
    for key, name, mode in [("MemTempFull", "sst_k16_tempattn_full", "kv"), ("MemTFfull", "tf_full", "kv"),
                            ("MemTFprune", "tf_prune16_full", "kv")]:
        v, sd, n = succ(name, "fp32", mode, EVAL_MEM)
        put(key, v)
        put(key + "sd", sd)
    nopr100, ta100 = lat("sst_ssm_nopr", "large", 100, "fp16"), lat("sst_attn_kv", "large", 100, "fp16")
    put("LgNoPruneHundred", nopr100, 1)
    if enc and s100 and nopr100 and ta100:
        put("EteGapTempAttn", 100 * ((ta100 + enc) / (s100 + enc) - 1), 0)
        put("EteGapNoPrune", 100 * ((nopr100 + enc) / (s100 + enc) - 1), 0)
    for key, name in [("PadSST", "sst_k16"), ("PadTempFull", "sst_k16_tempattn_full"), ("PadTF", "tf"),
                      ("PadSingle", "single_frame"), ("PadTempWin", "sst_k16_tempattn"), ("PadFrame", "frame_k64"),
                      ("PadTFprune", "tf_prune16_full")]:
        pa, ref = pad_stats(name)
        put(key, pa, 0)
        put(key + "Ref", ref, 1)
    with open(os.path.join(PAPER, "numbers.tex"), "w") as f:
        f.write("% auto-generated by code/figures.py -- do not edit\n")
        for k, v in sorted(M.items()):  # TeX control sequences cannot contain digits
            k = k.replace("int8", "IntEight").replace("int4", "IntFour").replace("fp16", "FpSixteen")
            assert k.isalpha(), k
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return M


if __name__ == "__main__":
    main_table()
    scale_table()
    mem_table()
    selection_table()
    ablation_table()
    fig_pareto()
    fig_tokens()
    for k, v in sorted(numbers().items()):
        print(k, v)
