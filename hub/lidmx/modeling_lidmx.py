"""LIDM-X: a two-pass typed-decision model on UltraBERT.

Pass A reads `<start> state <sep> question`. Pass B reads each option as `<start> <mask> option`, one encoder row per
(question, option); at every encoder layer each option token attends to its own question's pass-A keys and values
plus its own tokens, never to other options. Every option starts at position len(pass A), so scores do not depend on
option order. A softmax mix over the layers of each pass feeds a 2-block fusion head (self-attention over a question's
option tokens, cross-attention to pass A); each option is scored at its <mask> marker, plus a learned weight times the
cosine of the pooled passes. Softmax per question; optional temperatures per question type and option count.

Usage:
    model = AutoModel.from_pretrained(repo, trust_remote_code=True).to("cuda")
    tok = AutoTokenizer.from_pretrained(repo)
    model.decide(tok, state, [{"type": "choice", "instructions": "...", "criteria": ["a", "b"]},
                              {"type": "noul", "instructions": "Is ...?"}])
"""
import json
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.ultrabert.configuration_ultrabert import UltrabertConfig
from transformers.models.ultrabert.modeling_ultrabert import (
    UltrabertModel,
    UltrabertPreTrainedModel,
    apply_rotary_pos_emb,
)

from .configuration_lidmx import LidmxConfig

MARKER_POS = 1  # each option's <mask> marker, right after the start token
BUCKETS = ((2, 2), (3, 4), (5, 8), (9, 16), (17, 10**6))
TYPES = ("choice", "noul", "score")


def _bucket(n: int) -> str:
    return next(f"{lo}-{hi}" if hi < 10**6 else f"{lo}+" for lo, hi in BUCKETS if lo <= n <= hi)


def _masked_mean(x, m):
    m = m.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(-2) / m.sum(-2).clamp(min=1)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.d, self.heads = d, heads
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)

    def forward(self, x, ctx, ctx_mask):
        w = self.Wqkv.weight
        q = F.linear(x, w[: self.d])
        k, v = F.linear(ctx, w[self.d:]).chunk(2, dim=-1)
        b, tq, h = x.shape[0], x.shape[1], self.heads
        q, k, v = (t.view(b, -1, h, self.d // h).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask[:, None, None, :])
        return self.Wo(o.transpose(1, 2).reshape(b, tq, self.d))


class GatedFFN(nn.Module):
    def __init__(self, d: int, inter: int, act: str):
        super().__init__()
        self.act = {"gelu": F.gelu, "silu": F.silu}[act]
        self.Wi = nn.Linear(d, 2 * inter, bias=False)
        self.Wo = nn.Linear(inter, d, bias=False)

    def forward(self, x):
        a, g = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(self.act(a) * g)


class FusionBlock(nn.Module):
    def __init__(self, d: int, heads: int, inter: int, act: str):
        super().__init__()
        self.self_attn = Attention(d, heads)
        self.cross_attn = Attention(d, heads)
        self.ffn = GatedFFN(d, inter, act)
        self.pre = nn.ModuleList(nn.LayerNorm(d, bias=False) for _ in range(3))
        self.post = nn.ModuleList(nn.LayerNorm(d, bias=False) for _ in range(3))

    def forward(self, x, x_mask, ctx, ctx_mask):
        h = self.pre[0](x)
        x = x + self.post[0](self.self_attn(h, h, x_mask))
        x = x + self.post[1](self.cross_attn(self.pre[1](x), ctx, ctx_mask))
        return x + self.post[2](self.ffn(self.pre[2](x)))


class FusionHead(nn.Module):
    def __init__(self, d: int, heads: int, inter: int, n_blocks: int, act: str):
        super().__init__()
        self.blocks = nn.ModuleList(FusionBlock(d, heads, inter, act) for _ in range(n_blocks))
        self.norm = nn.LayerNorm(d, bias=False)

    def forward(self, x, x_mask, ctx, ctx_mask):
        for b in self.blocks:
            x = b(x, x_mask, ctx, ctx_mask)
        return self.norm(x)


class LidmxModel(UltrabertPreTrainedModel):
    config_class = LidmxConfig
    base_model_prefix = "lidmx"
    _no_split_modules: ClassVar[list[str]] = ["UltrabertDecoderLayer", "FusionBlock"]

    def __init__(self, config: LidmxConfig):
        super().__init__(config)
        ec = UltrabertConfig(**config.encoder_config)
        assert ec.num_key_value_heads == ec.num_attention_heads, "grouped key/value heads are not supported"
        self.encoder = UltrabertModel(ec)
        d, n_layers = ec.hidden_size, ec.num_hidden_layers
        self.mix_a = nn.Parameter(torch.zeros(n_layers))  # softmax layer mix per pass
        self.mix_b = nn.Parameter(torch.zeros(n_layers))
        self.head = FusionHead(d, ec.num_attention_heads, ec.intermediate_size, config.n_blocks, config.act)
        self.scorer = nn.Linear(d, 1)
        self.dual_scale = nn.Parameter(torch.tensor(1.0))
        self.post_init()

    # ------------------------------------------------------------------ encoder: both passes, layer by layer
    def _passes(self, a_ids, a_mask, o_ids, o_mask, owner):
        """Per-layer outputs of pass A (Q x Ta x d) and of the option rows (U x To x d); owner[u] = question of row u.
        Local layers keep UltraBERT's bidirectional window |pos_q - pos_k| <= sliding_window on these positions."""
        enc, cfg = self.encoder, self.encoder.config
        heads = cfg.num_attention_heads
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        w, dev = cfg.sliding_window, a_ids.device
        ta, to = a_ids.shape[1], o_ids.shape[1]
        pos_a = torch.arange(ta, device=dev)
        pos_o = a_mask.sum(1)[owner][:, None] + torch.arange(to, device=dev)
        # True = may attend; the diagonal only keeps padded query rows finite (their outputs are never used)
        full_a = a_mask[:, None, None, :] | torch.eye(ta, dtype=torch.bool, device=dev)
        local_a = full_a & ((pos_a[:, None] - pos_a[None]).abs() <= w)
        to_a = a_mask[owner][:, None, None, :]
        to_o = o_mask[:, None, None, :] | torch.eye(to, dtype=torch.bool, device=dev)
        near_a = ((pos_o[:, :, None] - pos_a[None, None]).abs() <= w)[:, None]
        near_o = ((pos_o[:, :, None] - pos_o[:, None]).abs() <= w)[:, None]
        masks = {"full_attention": (full_a, torch.cat([to_a.expand(-1, -1, to, -1), to_o], -1)),
                 "sliding_attention": (local_a, torch.cat([to_a & near_a, to_o & near_o], -1))}
        h_a, h_o = enc.embed_tokens(a_ids), enc.embed_tokens(o_ids)
        rope = {lt: (enc.rotary_emb(h_a, pos_a[None].expand(len(a_ids), -1), lt), enc.rotary_emb(h_o, pos_o, lt))
                for lt in set(cfg.layer_types)}

        def qkv(layer, h, cos_sin):
            b, t, _ = h.shape
            x, att = layer.input_layernorm(h), layer.self_attn
            q, k, v = (p(x).view(b, t, heads, hd).transpose(1, 2) for p in (att.q_proj, att.k_proj, att.v_proj))
            q, k = apply_rotary_pos_emb(q, k, *cos_sin)
            return q, k, v

        def out(layer, o):
            return layer.self_attn.o_proj(o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1))

        outs_a, outs_o = [], []
        for i, layer in enumerate(enc.layers):
            (r_a, r_o), (m_a, m_o) = rope[cfg.layer_types[i]], masks[cfg.layer_types[i]]
            q_a, k_a, v_a = qkv(layer, h_a, r_a)
            q_o, k_o, v_o = qkv(layer, h_o, r_o)
            att_o = F.scaled_dot_product_attention(q_o, torch.cat([k_a[owner], k_o], 2), torch.cat([v_a[owner], v_o], 2),
                                                   attn_mask=m_o)
            h_a = h_a + out(layer, F.scaled_dot_product_attention(q_a, k_a, v_a, attn_mask=m_a))
            h_o = h_o + out(layer, att_o)
            h_a = h_a + layer.mlp(layer.post_attention_layernorm(h_a))
            h_o = h_o + layer.mlp(layer.post_attention_layernorm(h_o))
            outs_a.append(h_a)
            outs_o.append(h_o)
        outs_a[-1], outs_o[-1] = enc.norm(h_a), enc.norm(h_o)  # the last layer's output is after the final norm
        return outs_a, outs_o

    @staticmethod
    def _mix(h, w):
        """Softmax mix of per-layer LayerNormed states (the raw residual stream grows by orders of magnitude)."""
        w = w.softmax(0)
        out = 0
        for wi, hi in zip(w, h):
            out = out + wi * F.layer_norm(hi.float(), hi.shape[-1:])
        return out.to(h[0].dtype)

    def forward(self, a_ids, a_mask, o_ids, o_mask, owner, opt_idx, opt_mask):
        """Q x N option logits (-inf on padded options). opt_idx / opt_mask: Q x N option rows of each question."""
        ha, ho = self._passes(a_ids, a_mask, o_ids, o_mask, owner)
        a, o_all = self._mix(ha, self.mix_a), self._mix(ho, self.mix_b)
        q, n = opt_idx.shape
        to = o_mask.shape[1]
        # each question's real option tokens packed to the front (the head is permutation-equivariant)
        flat = (o_mask[opt_idx] & opt_mask[..., None]).reshape(q, n * to)
        pos = flat.cumsum(1) - 1
        rows, cols = flat.nonzero(as_tuple=True)
        x0 = o_all.new_zeros(q, int(flat.sum(1).max()), o_all.shape[-1])
        x0[rows, pos[rows, cols]] = o_all[opt_idx[rows, cols // to], cols % to]
        x_mask = torch.zeros(x0.shape[:2], dtype=torch.bool, device=x0.device)
        x_mask[rows, pos[rows, cols]] = True
        x = self.head(x0, x_mask, a, a_mask)
        slot = pos[:, MARKER_POS::to].clamp(min=0)  # each option's marker in the packed layout
        vec = x.gather(1, slot[..., None].expand(-1, -1, x.shape[-1]))
        logits = self.scorer(vec).squeeze(-1).float()
        o_mean = _masked_mean(o_all, o_mask)[opt_idx]
        cos = F.cosine_similarity(_masked_mean(a, a_mask)[:, None].float(), o_mean.float(), dim=-1)
        return (logits + self.dual_scale * cos).masked_fill(~opt_mask, float("-inf"))

    # ------------------------------------------------------------------ typed decisions
    @staticmethod
    def options(item: dict) -> list:
        return ["no", "yes"] if item["type"] == "noul" else list(item["criteria"])

    def _inputs(self, tokenizer, items):
        dev = self.device
        opts = [self.options(it) for it in items]
        a = tokenizer([it["state"] for it in items], [it["instructions"] for it in items], padding=True,
                      truncation="only_first", max_length=self.config.max_len, return_tensors="pt").to(dev)
        o = tokenizer([f"{tokenizer.mask_token} {t}" for op in opts for t in op], padding=True, truncation=True,
                      max_length=self.config.max_opt_len, return_tensors="pt").to(dev)
        assert (o["input_ids"][:, MARKER_POS] == tokenizer.mask_token_id).all(), "option marker not at position 1"
        owner = torch.tensor([i for i, op in enumerate(opts) for _ in op], device=dev)
        n = max(map(len, opts))
        opt_idx = torch.zeros(len(items), n, dtype=torch.long, device=dev)
        opt_mask = torch.zeros(len(items), n, dtype=torch.bool, device=dev)
        start = 0
        for i, op in enumerate(opts):
            opt_idx[i, : len(op)] = torch.arange(start, start + len(op), device=dev)
            opt_mask[i, : len(op)] = True
            start += len(op)
        return (a["input_ids"], a["attention_mask"].bool(), o["input_ids"], o["attention_mask"].bool(), owner,
                opt_idx, opt_mask)

    def temperature(self, kind: str, n_options: int) -> float:
        t = self.config.temperatures
        return (t.get(f"{kind}|{_bucket(n_options)}") or t.get(kind) or {"t": 1.0})["t"]

    @torch.no_grad()
    def predict(self, tokenizer, items, calibrated: bool = True, batch_size: int = 16, bf16=None):
        """items: [{"state": str, "type": "choice" | "noul" | "score", "instructions": str, "criteria": [str, ...]}]
        ("criteria" for choice and score; score levels in order). Returns per item {"probs", "index", "answer",
        "confidence"}; answer = the option text (choice, score) or a bool (noul). calibrated: apply the fitted
        temperatures. bf16: autocast on CUDA (default on CUDA)."""
        for it in items:
            assert it["type"] in TYPES, f"unknown question type {it['type']!r}"
        bf16 = self.device.type == "cuda" if bf16 is None else bf16
        out = []
        for s in range(0, len(items), batch_size):
            chunk = items[s:s + batch_size]
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = self(*self._inputs(tokenizer, chunk)).float()
            for it, lg in zip(chunk, logits):
                lg = lg[: len(self.options(it))]
                if calibrated:
                    lg = lg / self.temperature(it["type"], len(lg))
                p = lg.softmax(-1)
                k = int(p.argmax())
                answer = bool(k) if it["type"] == "noul" else self.options(it)[k]
                out.append({"probs": p.tolist(), "index": k, "answer": answer, "confidence": float(p[k])})
        return out

    def decide(self, tokenizer, state, questions, **kwargs):
        """One state, several questions. state: text, or a dict / list serialised as JSON."""
        state = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        return self.predict(tokenizer, [dict(q, state=state) for q in questions], **kwargs)
