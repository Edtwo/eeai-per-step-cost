"""Policies compared in the paper.

TFPolicy   : transformer VLA baseline. Language token + T frames x N patch tokens,
             block-causal attention, per-frame readout. Supports exact sliding-window
             recompute and a streaming KV cache. Optional per-frame token pruning.
SSTPolicy  : Sparse-Token State-Space policy (proposed). Per frame: language-conditioned
             top-k token selection -> small spatial transformer over k+1 tokens -> one
             frame embedding -> selective diagonal SSM recurrence over time -> action.
             Optional temporal attention instead of the SSM (ablation).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def split(self, x):
        B, S, _ = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        return q, k, v

    def merge(self, o):
        B, h, S, dh = o.shape
        return self.out(o.transpose(1, 2).reshape(B, S, h * dh))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, h)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask=None):
        q, k, v = self.attn.split(self.n1(x))
        x = x + self.attn.merge(F.scaled_dot_product_attention(q, k, v, attn_mask=mask))
        return x + self.mlp(self.n2(x))

    def forward_cached(self, x, past_kv, mask=None):
        """x: new tokens; past_kv: (k, v) of earlier tokens or None. Returns x, (k_new, v_new)."""
        q, k, v = self.attn.split(self.n1(x))
        if past_kv is not None:
            K, V = torch.cat([past_kv[0], k], 2), torch.cat([past_kv[1], v], 2)
        else:
            K, V = k, v
        x = x + self.attn.merge(F.scaled_dot_product_attention(q, K, V, attn_mask=mask))
        # cache contiguous copies: k/v are views into the fused qkv output, which would keep q alive too
        return x + self.mlp(self.n2(x)), (k.contiguous(), v.contiguous())


class PatchEncoder(nn.Module):
    """CoordConv + FiLM-conditioned conv stem (RT-1 / BC-Z style) -> grid of N visual tokens."""

    def __init__(self, d, img=64, patch=8, stem=True):
        super().__init__()
        if stem:  # hybrid stem: three stride-2 stages -> (img/8)^2 tokens
            chans, strides = [32, 64, 64, 64], [1, 2, 2, 2]
        else:  # single patchify conv (deployment-scale proxy)
            chans, strides = [d], [patch]
        cin, convs = 5, []
        for c, s in zip(chans, strides):
            k = 3 if stem else patch
            convs.append(nn.Conv2d(cin, c, k, stride=s, padding=1 if stem else 0))
            cin = c
        self.convs = nn.ModuleList(convs)
        self.film = nn.Linear(d, 2 * chans[-1])  # FiLM on the final feature map
        self.out = nn.Linear(chans[-1], d)
        self.n = (img // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, self.n, d) * 0.02)

    def forward(self, img, lang):  # img uint8 (B,H,W,3), lang (B,d)
        x = img.permute(0, 3, 1, 2).float() / 255.0 - 0.5 if img.dtype == torch.uint8 else img.permute(0, 3, 1, 2)
        x = x.to(self.pos.dtype)
        B, _, H, W = x.shape  # CoordConv: append normalised pixel coordinates
        yy = torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        xx = torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        x = torch.cat([x, xx, yy], 1)
        for conv in self.convs:
            x = F.relu(conv(x))
        g, b = self.film(lang).chunk(2, -1)
        x = x * (1 + g[:, :, None, None]) + b[:, :, None, None]
        x = self.out(x.flatten(2).transpose(1, 2))
        return x + self.pos


class LangEncoder(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, 16, d) * 0.02)

    def forward(self, ids):  # (B,L)
        e = self.emb(ids) + self.pos[:, : ids.shape[1]]
        m = (ids > 0).to(e.dtype).unsqueeze(-1)
        e = e * m
        return self.mlp(e.sum(1) / m.sum(1).clamp(min=1))


class Tokenizer(nn.Module):
    """Shared visual tokenizer: FiLM(instruction) conv stem -> N tokens. Pretrained once, then frozen."""

    def __init__(self, d, vocab=11, img=64, patch=8, stem=True):
        super().__init__()
        self.enc = PatchEncoder(d, img, patch, stem)
        self.lang = LangEncoder(vocab, d)
        self.n = self.enc.n

    def film_lang(self, ids):
        return self.lang(ids)

    def forward(self, img, film):  # film = film_lang(ids), cached per rollout
        return self.enc(img, film)


class TokenScorer(nn.Module):
    """Language-conditioned relevance score per visual token."""

    def __init__(self, d, mode="learned"):
        super().__init__()
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(2 * d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def forward(self, x, lang, k):
        B, N, d = x.shape
        if self.mode == "learned":
            s = self.net(torch.cat([x, lang[:, None].expand(B, N, d)], -1)).squeeze(-1)
        elif self.mode == "norm":
            s = x.norm(dim=-1)
        elif self.mode == "random":
            s = torch.rand(B, N, device=x.device, dtype=x.dtype)
        else:
            raise ValueError(self.mode)
        if k >= N:
            idx = torch.arange(N, device=x.device).expand(B, N)
            kept = x
            sk = s
        else:
            sk, idx = s.topk(k, dim=1)
            kept = x.gather(1, idx[..., None].expand(B, k, d))
        if self.mode == "learned":
            kept = kept * torch.sigmoid(sk)[..., None] * 2.0  # gate keeps scorer differentiable
        return kept, idx, s


class AttnSelector(nn.Module):
    """Instruction-query token selection (EViT-style): one transformer block over [q; N tokens].
    Tokens are ranked by the attention the query pays them (mean over heads); the block outputs of
    the top-k tokens and the updated query are passed on. Cost depends on N only, never on history."""

    def __init__(self, d, heads, rank="attn"):
        super().__init__()
        self.blk = Block(d, heads)
        # rank: "attn" (query attention; default) or a control applied to the SAME post-block tokens:
        # "random", "norm" (feature norm), "mlp" (instruction-conditioned MLP scorer with sigmoid gate)
        self.rank = rank
        if rank == "mlp":
            self.net = nn.Sequential(nn.Linear(2 * d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def forward(self, x, q, k):
        B, N, d = x.shape
        blk = self.blk
        X = torch.cat([q[:, None], x], 1)
        Q, K, V = blk.attn.split(blk.n1(X))
        att = (Q @ K.transpose(-1, -2) * Q.shape[-1] ** -0.5).softmax(-1)
        X = X + blk.attn.merge(att @ V)
        X = X + blk.mlp(blk.n2(X))
        if k >= N:
            idx = torch.arange(N, device=x.device).expand(B, N)
            return X[:, 1:], idx, X[:, 0]
        if k <= 0:  # query-only: the frame embedding comes from the updated query alone
            return X[:, 1:1], torch.zeros(B, 0, dtype=torch.long, device=x.device), X[:, 0]
        toks = X[:, 1:]
        if self.rank == "attn":
            s = att[:, :, 0, 1:].mean(1)
        elif self.rank == "random":
            s = torch.rand(B, N, device=x.device, dtype=x.dtype)
        elif self.rank == "norm":
            s = toks.norm(dim=-1)
        else:
            s = self.net(torch.cat([toks, q[:, None].expand(B, N, d)], -1)).squeeze(-1)
        sk, idx = s.topk(k, dim=1)
        kept = toks.gather(1, idx[..., None].expand(B, k, d))
        if self.rank == "mlp":
            kept = kept * torch.sigmoid(sk)[..., None] * 2.0
        return kept, idx, X[:, 0]


class TFPolicy(nn.Module):
    def __init__(self, d=128, heads=4, layers=4, vocab=11, img=64, patch=8, stem=True, prune_k=None, max_t=128, act_dim=3):
        super().__init__()
        self.tok = Tokenizer(d, vocab, img, patch, stem)
        self.lang = LangEncoder(vocab, d)
        self.N = self.tok.n
        self.k = prune_k or self.N
        self.selector = AttnSelector(d, heads) if prune_k else None
        self.tpos = nn.Embedding(max_t, d)
        nn.init.normal_(self.tpos.weight, std=0.02)
        self.readout = nn.Parameter(torch.randn(1, 1, d) * 0.02)  # per-frame action readout token (Octo-style)
        self.prop = nn.Linear(3, d)  # proprioception enters through the readout token
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, act_dim))
        self.max_t = max_t

    def frame_tokens(self, x, lang, prop):
        """visual tokens (B,N,d) -> (B,k+1,d): k kept tokens + readout token (before time embedding)."""
        if self.selector is not None:
            x, idx, _ = self.selector(x, lang + self.prop(prop), self.k)
            self._last_idx = idx
        # instruction-conditioned readout query (same query construction as SST's spatial mixer)
        return torch.cat([x, (self.readout + (lang + self.prop(prop))[:, None])], 1)

    def _mask(self, T, k, device):
        fid = torch.cat([torch.full((1,), -1, device=device), torch.arange(T, device=device).repeat_interleave(k)])
        m = fid[None, :] <= fid[:, None]
        m[0, 1:] = False
        return m

    def forward(self, vis, ids, tsteps, prop):
        """Training / exact recompute. vis (B,T,N,d) tokenizer output, tsteps (B,T) absolute time,
        prop (B,T,3) proprioception. -> (B,T,A)."""
        B, T = vis.shape[:2]
        lang = self.lang(ids)
        x = self.frame_tokens(vis.flatten(0, 1), lang.repeat_interleave(T, 0), prop.flatten(0, 1))
        k = x.shape[1]
        x = x.view(B, T, k, -1) + self.tpos(tsteps.clamp(max=self.max_t - 1))[:, :, None]
        x = torch.cat([lang[:, None], x.flatten(1, 2)], 1)
        mask = self._mask(T, k, x.device)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm(x[:, 1:].reshape(B, T, k, -1)[:, :, -1])
        return self.head(x)

    # ---- streaming inference --------------------------------------------------------
    def stream_init(self, ids, window, mode="kv"):
        lang = self.lang(ids)
        return dict(lang=lang, film=self.tok.film_lang(ids), window=window, mode=mode, frames=[], kv=None, t=0)

    @torch.no_grad()
    def stream_step(self, st, img, prop):
        lang = st["lang"]
        B = img.shape[0]
        tok = self.frame_tokens(self.tok(img, st["film"]), lang, prop)
        tpos = self.tpos(torch.full((B,), min(st["t"], self.max_t - 1), device=img.device, dtype=torch.long))
        tok = tok + tpos[:, None]
        st["t"] += 1
        k = tok.shape[1]
        if st["mode"] == "recompute":
            st["frames"].append(tok)
            st["frames"] = st["frames"][-st["window"]:]
            T = len(st["frames"])
            x = torch.cat([lang[:, None]] + st["frames"], 1)
            mask = self._mask(T, k, x.device)
            for blk in self.blocks:
                x = blk(x, mask)
            out = self.norm(x[:, -1])
            return self.head(out)
        # KV cache: lang token kv + per-frame kv, sliding window of `window` frames
        if st["kv"] is None:
            x = lang[:, None]
            st["kv"] = []
            for blk in self.blocks:
                x, kv = blk.forward_cached(x, None)
                st["kv"].append(dict(lang=kv, frames=[]))
        x = tok
        for blk, c in zip(self.blocks, st["kv"]):
            keep = c["frames"][-(st["window"] - 1):] if st["window"] > 1 else []
            pk = torch.cat([c["lang"][0]] + [f[0] for f in keep], 2)
            pv = torch.cat([c["lang"][1]] + [f[1] for f in keep], 2)
            x, kv = blk.forward_cached(x, (pk, pv))
            c["frames"] = keep + [kv]
        return self.head(self.norm(x[:, -1]))


class SSMLayer(nn.Module):
    """Selective diagonal state-space layer (Mamba-style, no conv), residual + pre-norm."""

    def __init__(self, d, state=16, expand=2):
        super().__init__()
        di = expand * d
        self.di, self.N = di, state
        self.chunk = 4
        self.dt_rank = max(8, d // 16)
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * di)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * state)
        self.dt_proj = nn.Linear(self.dt_rank, di)
        self.out_proj = nn.Linear(di, d)
        A = torch.arange(1, state + 1, dtype=torch.float32).repeat(di, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(di))
        with torch.no_grad():
            dt = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def _proj(self, x):
        u, z = self.in_proj(self.norm(x)).chunk(2, -1)
        u = F.silu(u)
        dt, Bm, Cm = self.x_proj(u).split([self.dt_rank, self.N, self.N], -1)
        dt = F.softplus(self.dt_proj(dt))
        return u, z, dt, Bm, Cm

    def forward(self, x, h=None):  # x (B,L,d)
        Bsz, L, _ = x.shape
        u, z, dt, Bm, Cm = self._proj(x)
        A = -torch.exp(self.A_log.float()).to(x.dtype)
        logA = dt[..., None] * A  # (B,L,di,N), <= 0
        dBu = (dt * u)[..., None] * Bm[:, :, None, :]
        if h is None:
            h = x.new_zeros(Bsz, self.di, self.N)
        # chunked scan (exact): closed form inside chunks of C steps, recurrence across chunks
        C = self.chunk
        pad = (-L) % C
        if pad:
            logA = F.pad(logA, (0, 0, 0, 0, 0, pad))
            dBu = F.pad(dBu, (0, 0, 0, 0, 0, pad))
        nc = (L + pad) // C
        logA = logA.view(Bsz, nc, C, self.di, self.N)
        dBu = dBu.view(Bsz, nc, C, self.di, self.N)
        cum = logA.cumsum(2)  # (B,nc,C,di,N)
        tri = torch.ones(C, C, dtype=torch.bool, device=x.device).tril()
        hs = []
        for c in range(nc):
            lc = cum[:, c]  # (B,C,di,N)
            seg = (lc[:, :, None] - lc[:, None, :]).masked_fill(~tri[None, :, :, None, None], float("-inf"))
            hc = (seg.exp() * dBu[:, c][:, None]).sum(2) + lc.exp() * h[:, None]
            h = hc[:, -1]
            hs.append(hc)
        hs = torch.cat(hs, 1)[:, :L]
        y = (hs * Cm[:, :, None, :]).sum(-1) + self.D * u
        return x + self.out_proj(y * F.silu(z)), h

    def step(self, x, h):  # x (B,d), h (B,di,N)
        u, z, dt, Bm, Cm = self._proj(x)
        A = -torch.exp(self.A_log.float()).to(x.dtype)
        h = torch.exp(dt[..., None] * A) * h + (dt * u)[..., None] * Bm[:, None, :]
        y = (h * Cm[:, None, :]).sum(-1) + self.D * u
        return x + self.out_proj(y * F.silu(z)), h


class SSTPolicy(nn.Module):
    def __init__(self, d=128, heads=4, spatial_layers=2, temporal_layers=4, vocab=11, img=64, patch=8, stem=True,
                 k=16, scorer="attn", temporal="ssm", state=16, max_t=128, act_dim=3, pool="query", gru_layers=2):
        super().__init__()
        self.tok = Tokenizer(d, vocab, img, patch, stem)
        self.lang = LangEncoder(vocab, d)
        self.N = self.tok.n
        self.k = k
        if scorer == "attn" or scorer.startswith("post_"):  # selector block doubles as first spatial block
            self.selector, self.scorer = AttnSelector(d, heads, "attn" if scorer == "attn" else scorer[5:]), None
            self.spatial = nn.ModuleList([Block(d, heads) for _ in range(spatial_layers - 1)])
        else:  # ablations: MLP scorer ("learned"), feature norm, random
            self.selector, self.scorer = None, TokenScorer(d, scorer)
            self.spatial = nn.ModuleList([Block(d, heads) for _ in range(spatial_layers)])
        self.temporal_kind = temporal
        self.pool = pool  # "query": frame embedding = query slot; "mean": average of all token outputs
        if temporal == "ssm":
            self.temporal = nn.ModuleList([SSMLayer(d, state) for _ in range(temporal_layers)])
        elif temporal == "gru":  # fixed-size recurrent baseline (RoboFlamingo-style), residual around the GRU
            self.temporal = nn.GRU(d, d, num_layers=gru_layers, batch_first=True)
            self.gru_norm = nn.LayerNorm(d)
        else:  # causal attention over frame embeddings; param-matched (one block ~ two SSM layers)
            self.temporal = nn.ModuleList([Block(d, heads) for _ in range(max(1, temporal_layers // 2))])
            self.tpos = nn.Embedding(max_t, d)
            nn.init.normal_(self.tpos.weight, std=0.02)
        self.max_t = max_t
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, act_dim))
        self.prop = nn.Linear(3, d)  # proprioception enters through the query (instruction) token

    def frame_embed(self, x, lang, prop):  # x: visual tokens (B,N,d)
        q = lang + self.prop(prop)
        if self.selector is not None:
            kept, idx, q = self.selector(x, q, self.k)
        else:
            kept, idx, _ = self.scorer(x, lang, self.k)
        self._last_idx = idx
        x = torch.cat([q[:, None], kept], 1)
        for blk in self.spatial:
            x = blk(x)
        return x[:, 1:].mean(1) if self.pool == "mean" else x[:, 0]

    def forward(self, vis, ids, tsteps, prop):
        B, T = vis.shape[:2]
        lang = self.lang(ids)
        e = self.frame_embed(vis.flatten(0, 1), lang.repeat_interleave(T, 0), prop.flatten(0, 1)).view(B, T, -1)
        if self.temporal_kind == "ssm":
            for layer in self.temporal:
                e, _ = layer(e)
        elif self.temporal_kind == "gru":
            e = e + self.temporal(self.gru_norm(e))[0]
        else:
            e = e + self.tpos(tsteps.clamp(max=self.max_t - 1))
            mask = torch.ones(T, T, dtype=torch.bool, device=e.device).tril()
            for blk in self.temporal:
                e = blk(e, mask)
        return self.head(self.norm(e))

    def stream_init(self, ids, window=None, mode=None):
        nh = len(self.temporal) if isinstance(self.temporal, nn.ModuleList) else 1
        return dict(lang=self.lang(ids), film=self.tok.film_lang(ids), h=[None] * nh, kv=None, window=window, t=0)

    @torch.no_grad()
    def stream_step(self, st, img, prop):
        e = self.frame_embed(self.tok(img, st["film"]), st["lang"], prop)
        B = e.shape[0]
        if self.temporal_kind == "ssm":
            for i, layer in enumerate(self.temporal):
                h = st["h"][i]
                if h is None:
                    h = e.new_zeros(B, layer.di, layer.N)
                e, st["h"][i] = layer.step(e, h)
        elif self.temporal_kind == "gru":
            out, st["h"][0] = self.temporal(self.gru_norm(e)[:, None], st["h"][0])
            e = e + out[:, 0]
        else:
            e = e + self.tpos(torch.full((B,), min(st["t"], self.max_t - 1), device=e.device, dtype=torch.long))
            x = e[:, None]
            if st["kv"] is None:
                st["kv"] = [[] for _ in self.temporal]
            for i, blk in enumerate(self.temporal):
                keep = st["kv"][i][-(st["window"] - 1):] if st["window"] > 1 else []
                past = (torch.cat([c[0] for c in keep], 2), torch.cat([c[1] for c in keep], 2)) if keep else None
                x, kv = blk.forward_cached(x, past)
                st["kv"][i] = keep + [kv]
            e = x[:, 0]
        st["t"] += 1
        return self.head(self.norm(e))


def build(cfg):
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    cfg.pop("full", None)
    return TFPolicy(**cfg) if kind == "tf" else SSTPolicy(**cfg)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
