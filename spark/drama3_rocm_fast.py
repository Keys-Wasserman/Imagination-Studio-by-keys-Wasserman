"""Drama 3's single-frame step for ``drama3_rocm.py``: the whole frame (main-token draw, the 13 tower layers and the
9 code draws, then the backbone's 40 layers on the new frame) as one function over static buffers, compiled by
torch.compile (Triton on ROCm) and, unless ``DRAMA3_ROCM_GRAPH=0``, replayed as one HIP graph.

The prompt is prefilled by transformers' own forwards (``drama3_rocm.generate``); its caches are then copied into the
static buffers here (``prime``). The math is the same as transformers' Qwen3.5 MoE decode path (zero-centred RMSNorm,
gated full attention with partial rotate-half rotary, the gated delta rule's recurrent form with its causal
convolution, the routed FP8 experts plus the gated shared expert) and TensorFold's tower and sampler; sampling draws
with the Gumbel-max trick over noise drawn outside the graph from the take's seeded generator, which is the same
categorical draw over the kept candidates.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from drama3_rocm import attend_one

bf16 = torch.bfloat16


def lin(x, w):
    """One row times w.T as a float32 reduction (compiled to a Triton kernel; rocBLAS's GEMV is ~2.5x slower here)."""
    return (x.float().unsqueeze(-2) * w.float()).sum(-1).to(x.dtype)


def gumbel(u: torch.Tensor) -> torch.Tensor:
    return -torch.log(-torch.log(u.clamp(1e-10, 1.0 - 1e-7)))


def draw(logits, temperature, top_k: int, top_p, noise):
    """TensorFold's draw (top-k, then top-p over the whole distribution's cumulative probability, rank 0 kept) as a
    Gumbel-max choice. logits [B, V] float32; noise [B, V] uniform; temperature, top_p: 0-d tensors."""

    scaled = logits / temperature.clamp(min=1e-5)
    values, top = torch.topk(scaled, top_k, dim=-1)
    cumulative = torch.cumsum(torch.exp(values - torch.logsumexp(scaled, -1, keepdim=True)), -1)
    dropped = cumulative > top_p
    dropped = torch.cat([torch.zeros_like(dropped[..., :1]), dropped[..., 1:]], -1)
    g = gumbel(noise[..., :top_k])
    choice = torch.argmax(values.masked_fill(dropped, -float("inf")) + g, -1, keepdim=True)
    return top.gather(-1, choice)[..., 0]


class Fast:
    def __init__(self, m, cap: int, device: str = "cuda") -> None:
        self.m, self.cap, self.device = m, cap, device
        bb, cfg = m.backbone, m.tcfg
        self.eps = cfg.rms_norm_eps
        self.top_experts = int(cfg.num_experts_per_tok)
        self.kinds = list(cfg.layer_types)
        self.L = []
        self.conv, self.rec, self.kc, self.vc = {}, {}, {}, {}
        for i, layer in enumerate(bb.layers):
            p = {"in": layer.input_layernorm.weight, "post": layer.post_attention_layernorm.weight}
            mlp = layer.mlp
            p.update(router=mlp.gate.weight, sg=mlp.shared_expert.gate_proj.weight, su=mlp.shared_expert.up_proj.weight,
                     sd=mlp.shared_expert.down_proj.weight, sgate=mlp.shared_expert_gate.weight, ex=mlp.experts)
            if self.kinds[i] == "linear_attention":
                la = layer.linear_attn
                p.update(qkv=la.in_proj_qkv.weight, z=la.in_proj_z.weight, b=la.in_proj_b.weight, a=la.in_proj_a.weight,
                         convw=la.conv1d.weight[:, 0, :], dt=la.dt_bias, A=la.A_log, nw=la.norm.weight, out=la.out_proj.weight,
                         kd=la.head_k_dim, vd=la.head_v_dim, nk=la.num_k_heads, nv=la.num_v_heads)
                self.conv[i] = torch.zeros(1, la.conv_dim, la.conv_kernel_size, device=device, dtype=bf16)
                self.rec[i] = torch.zeros(1, la.num_v_heads, la.head_k_dim, la.head_v_dim, device=device, dtype=torch.float32)
            else:
                at = layer.self_attn
                p.update(q=at.q_proj.weight, k=at.k_proj.weight, v=at.v_proj.weight, o=at.o_proj.weight,
                         qn=at.q_norm.weight, kn=at.k_norm.weight, hd=at.head_dim, nh=cfg.num_attention_heads,
                         nkv=cfg.num_key_value_heads)
                self.kc[i] = torch.zeros(1, cfg.num_key_value_heads, cap, at.head_dim, device=device, dtype=bf16)
                self.vc[i] = torch.zeros(1, cfg.num_key_value_heads, cap, at.head_dim, device=device, dtype=bf16)
            self.L.append(p)
        self.final = bb.norm.weight
        inv = bb.rotary_emb.inv_freq.float()
        self.rot = inv.shape[0] * 2
        self.inv = inv
        self.arange = torch.arange(cap, device=device)
        self.graph = None

    # -- the backbone, one row
    def zc(self, x, w):  # Qwen3.5's zero-centred RMSNorm
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * (1.0 + w.float())).to(x.dtype)

    def linear_attn(self, i, p, x):
        qkv = lin(x, p["qkv"])[:, 0]  # [1, conv_dim]
        z = lin(x, p["z"])[:, 0]
        b = lin(x, p["b"])[:, 0]
        a = lin(x, p["a"])[:, 0]
        state = self.conv[i]
        new = torch.cat([state, qkv[:, :, None]], -1)
        state.copy_(new[:, :, -state.shape[-1]:])
        K = p["convw"].shape[-1]
        mixed = F.silu((new[:, :, -K:].float() * p["convw"].float()).sum(-1)).to(bf16)  # [1, conv_dim]
        kd, vd, nk, nv = p["kd"], p["vd"], p["nk"], p["nv"]
        q, k, v = torch.split(mixed, [kd * nk, kd * nk, vd * nv], -1)
        q = q.view(nk, kd).repeat_interleave(nv // nk, 0).float()
        k = k.view(nk, kd).repeat_interleave(nv // nk, 0).float()
        v = v.view(nv, vd).float()
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(kd)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b).float()[0]
        g = -p["A"].float().exp() * F.softplus(a.float() + p["dt"].float())[0]
        S = self.rec[i][0] * g.exp()[:, None, None]
        kv_mem = (S * k[:, :, None]).sum(-2)
        delta = (v - kv_mem) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        self.rec[i][0].copy_(S)
        o = (S * q[:, :, None]).sum(-2).to(bf16)  # [nv, vd]
        of = o.float()
        o = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps)).to(bf16)
        o = (p["nw"] * o).float() * F.silu(z.view(nv, vd).float())
        return lin(o.to(bf16).view(1, 1, nv * vd), p["out"])

    def full_attn(self, i, p, x, pos):
        hd, nh, nkv = p["hd"], p["nh"], p["nkv"]
        qg = lin(x, p["q"]).view(nh, 2 * hd)
        q, gate = qg[:, :hd], qg[:, hd:].reshape(1, 1, nh * hd)
        q = self.zc(q, p["qn"])
        k = self.zc(lin(x, p["k"]).view(nkv, hd), p["kn"])
        v = lin(x, p["v"]).view(nkv, hd)
        freqs = pos.float() * self.inv
        emb = torch.cat([freqs, freqs])
        cos, sin = emb.cos().to(bf16), emb.sin().to(bf16)

        def rope(t):
            r, rest = t[:, :self.rot], t[:, self.rot:]
            half = self.rot // 2
            rh = torch.cat([-r[:, half:], r[:, :half]], -1)
            return torch.cat([r * cos + rh * sin, rest], -1)

        q, k = rope(q), rope(k)
        self.kc[i].index_copy_(2, pos.view(1), k[None, :, None, :])
        self.vc[i].index_copy_(2, pos.view(1), v[None, :, None, :])
        out = attend_one(q, self.kc[i][0], self.vc[i][0], self.arange <= pos, hd ** -0.5)
        out = out.reshape(1, 1, nh * hd) * torch.sigmoid(gate)
        return lin(out, p["o"])

    def moe(self, p, x):
        x2 = x.view(1, -1)
        probs = torch.softmax(lin(x2, p["router"]).float(), -1)
        w, idx = torch.topk(probs, self.top_experts, -1)
        w = (w / w.sum(-1, keepdim=True)).to(bf16)
        routed = self.m.moe_decode(x2, idx, w, p["ex"].wgu, p["ex"].sgu, p["ex"].wd, p["ex"].sd)
        shared = lin(F.silu(lin(x2, p["sg"])) * lin(x2, p["su"]), p["sd"])
        shared = torch.sigmoid(lin(x2, p["sgate"])) * shared
        return (routed + shared).view(1, 1, -1)

    def backbone(self, x, pos):
        h = x
        for i, p in enumerate(self.L):
            y = self.zc(h, p["in"])
            y = self.linear_attn(i, p, y) if self.kinds[i] == "linear_attention" else self.full_attn(i, p, y, pos)
            h = h + y
            h = h + self.moe(p, self.zc(h, p["post"]))
        return self.zc(h, self.final)

    # -- one frame
    def frame(self, h, frame_in, window, bpos, tpos, noise_main, noise_codes, temperature, top_p, top_k: int):
        m = self.m
        logits = lin(h[:, -1], m.head_rows).float()
        first = m.cand_ids[draw(logits, temperature, top_k, top_p, noise_main[0:1])]
        again = m.cand_ids[draw(logits, torch.ones_like(temperature), 30, torch.full_like(top_p, 0.95), noise_main[1:2])]
        repeat = (window == first[:, None]).any(-1)
        sem_first = (first >= m.sem_begin) & (first < m.sem_begin + m.codebook_size)
        main = torch.where(repeat & sem_first, again, first)
        p_eos = torch.softmax(logits / temperature.clamp(min=1e-5), -1)[:, m.eos_index]
        code0 = (main - m.sem_begin).clamp(0, m.codebook_size - 1)
        semantic = m.is_semantic(main)[:, None]
        extra = m.code_sum(frame_in, 2, m.codebooks)
        extra = torch.where(m.is_semantic(frame_in[..., 0])[..., None], extra, torch.zeros_like(extra))
        t = self.tower
        x = h
        for i in range(m.shared_layers):
            x = t.layer(i, x, code0[:, None], semantic, extra if i == 0 else None, tpos.view(1))
        codes = [code0]
        for r, head in enumerate(m.heads_w):
            x = t.layer(m.shared_layers + r, x, codes[-1][:, None], semantic, None, tpos.view(1))
            codes.append(draw(lin(x[:, -1], head[:1024]).float(), temperature, top_k, top_p, noise_codes[r:r + 1]))
        frame = torch.stack([main, *codes], -1)[:, None]
        h2 = self.backbone(m.embed(frame), bpos)
        window2 = torch.cat([window[:, 1:], main[:, None]], 1)
        return frame, h2, window2, p_eos

    # -- the take
    def prime(self, cache, tower) -> None:
        """Copy transformers' caches after the prefill into the static buffers."""

        n = cache.get_seq_length()
        for i, kind in enumerate(self.kinds):
            if kind == "linear_attention":
                cs = cache.get_conv_state(i, state_idx=0)
                rs = cache.get_recurrent_state(i, state_idx=0)
                self.conv[i].zero_()
                width = min(cs.shape[-1], self.conv[i].shape[-1])
                self.conv[i][..., -width:].copy_(cs[..., -width:].to(bf16))
                self.rec[i].copy_(rs.float())
            else:
                layer = cache.layers[i]
                self.kc[i].zero_()
                self.vc[i].zero_()
                self.kc[i][:, :, :n].copy_(layer.keys[:, :, :n])
                self.vc[i][:, :, :n].copy_(layer.values[:, :, :n])
        self.tower = tower

    def setup(self, top_k: int):
        """Static inputs, the compiled frame and (DRAMA3_ROCM_GRAPH=1) its HIP graph, made once per top_k."""

        dev, m = self.device, self.m
        D = m.backbone.config.hidden_size
        self.s = {"h": torch.zeros(1, 1, D, device=dev, dtype=bf16),
                  "frame_in": torch.zeros(1, 1, m.codebooks + 1, device=dev, dtype=torch.long),
                  "window": torch.full((1, 16), -1, device=dev, dtype=torch.long),
                  "bpos": torch.zeros((), device=dev, dtype=torch.long), "tpos": torch.zeros((), device=dev, dtype=torch.long),
                  "nm": torch.rand(2, 4097, device=dev), "nc": torch.rand(m.codebooks - 1, 1024, device=dev),
                  "temp": torch.ones((), device=dev), "top_p": torch.full((), 0.9, device=dev)}
        self.top_k = top_k
        fn = self.frame
        if os.environ.get("DRAMA3_ROCM_COMPILE", "1") != "0":
            fn = torch.compile(self.frame, dynamic=False, fullgraph=False)
        self.fn = fn
        s = self.s

        def call():
            return fn(s["h"], s["frame_in"], s["window"], s["bpos"], s["tpos"], s["nm"], s["nc"], s["temp"], s["top_p"], top_k)

        self.call = call
        self.graph = None
        if os.environ.get("DRAMA3_ROCM_GRAPH", "1") != "0":
            # warm on a side stream, then capture (the step only reads and writes the static buffers above)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    call()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.out = call()
            self.graph = graph

    def step(self):
        if self.graph is not None:
            self.graph.replay()
            return self.out
        return self.call()
