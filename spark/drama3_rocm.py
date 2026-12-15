#!/usr/bin/env python3
"""Fish Audio Drama 3 on an AMD GPU: a PyTorch (ROCm) engine speaking the Voice tab's ``--serve`` protocol.

    $PREFIX/venv/bin/python -I spark/drama3_rocm.py --model ~/models/drama-3 --serve 1

Built with Fish Audio. Runs Fish's own checkpoint (fishaudio/drama-3) as it was downloaded: no conversion, nothing
written beside it. The backbone is transformers' Qwen3.5 MoE text model (its PyTorch linear-attention and
convolution fallbacks: no CUDA-only kernels); the routed experts stay FP8 E4M3 with their 128x128 block scales and
a decode step multiplies only the 8 chosen experts, dequantized inside one compiled (Triton) kernel; the 13-layer
codebook tower and the sampler follow TensorFold's MLX port (drama3-mlx 8f3d4b33: model.py, sampling.py,
generate.py), and the codec is Fish's reference code at the pinned commits ``spark/drama3_codec.py`` fetches.

The protocol is the one both TensorFold engines speak (app/voice.py ``Served``): one JSON request a line on stdin,
one JSON answer a line on stderr (log lines never start with ``{``); first ``{"ready": true, ...}``. A request:
``text`` (required), ``wav``, ``pcm``, ``ref_audio`` + ``ref_text``, ``seed``, ``temperature``, ``top_k``, ``top_p``,
``max_frames``, ``id``. There is no end-of-text check of its own (the app's ``redrawn`` runs Whisper), only the
model-side stop rule and a frame cap. The PCM is written when the take is done, not while it is drawn.

The weights are Fish Audio Materials (Fish Audio Community License v1.0): they stay on this machine.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FRAME_RATE = 44100 / 2048
RAS_WINDOW, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P = 16, 1.0, 30, 0.95
RESIDUAL_CODES = 1024  # a residual codebook of the codec; the tower's heads are 4096 wide
ENGINE = "drama3-rocm-torch"
WHITE_SPACE = "".join(map(chr, (*range(0x9, 0xE), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B))
                          + (0x2028, 0x2029, 0x202F, 0x205F, 0x3000)))
SPEAKER_TAG = re.compile(r"<\|speaker:([0-9]+)\|>")


def log(*parts) -> None:
    print("[drama3-rocm]", *parts, file=sys.stderr, flush=True)


def say(obj: dict) -> None:
    sys.stderr.write(json.dumps(obj) + "\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------------------------------------- prompt
TTS_INSTRUCTION = "convert the provided text to speech"
REFERENCE_INSTRUCTION = "convert the provided text to speech reference to the following:"
MESSAGE_END = "<|im_end|>\n"
GENERATION_START = "<|im_start|>assistant\n<|voice|>"
STRUCTURAL = ("<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "<|semantic:")


def with_speaker(text: str, speaker: int = 0) -> str:
    return text if SPEAKER_TAG.match(text.lstrip(WHITE_SPACE)) else f"<|speaker:{speaker}|> {text}"


def turns_on_lines(text: str) -> str:
    if len(SPEAKER_TAG.findall(text)) < 2:
        return text
    return re.sub(r"[" + re.escape(WHITE_SPACE) + r"]*(<\|speaker:\d+\|>)", r"\n\1", text).lstrip(WHITE_SPACE)


def build_rows(text: str, references: list, tokenizer, semantic_begin: int, codebooks: int = 10) -> np.ndarray:
    """int64 rows [N, 1 + codebooks] in the checkpoint's reference-bracket-v1 layout (TensorFold's prompt.py)."""

    for token in STRUCTURAL:
        if token in text:
            raise ValueError(f"{token} is written by the prompt builder, not caller text")
    segments: list = ["<|im_start|>system\n", REFERENCE_INSTRUCTION if references else TTS_INSTRUCTION]
    for i, (transcript, codes) in enumerate(references):
        tagged = with_speaker(transcript, 0)
        body = tagged.lstrip(WHITE_SPACE)
        lead = SPEAKER_TAG.match(body)
        transcript = lead.group(0) + tagged[:len(tagged) - len(body)] + body[lead.end():]
        segments += [f"\n\n[Reference {i + 1}]\nText: {transcript}\nSpeech: ", np.asarray(codes, dtype=np.int64)]
    segments += [MESSAGE_END, "<|im_start|>user\n", with_speaker(text, 0), MESSAGE_END, GENERATION_START]
    rows = []
    for segment in segments:
        if isinstance(segment, str):
            ids = np.asarray(tokenizer.encode(segment).ids, dtype=np.int64)
            block = np.zeros((ids.size, codebooks + 1), dtype=np.int64)
            block[:, 0] = ids
        else:
            block = np.concatenate([segment[:1] + semantic_begin, segment], axis=0).T
        rows.append(block)
    return np.concatenate(rows, axis=0)


def spoken_chars(text: str) -> int:
    return len(re.sub(r"<\|speaker:\d+\|>|\[[^\]]*\]", "", text).strip(WHITE_SPACE))


# ---------------------------------------------------------------------------------------------------------- model
def attend_one(q, K, V, keep, scale):
    """One query row of grouped-query attention: q [heads, d]; K, V [kv_heads, rows, d]; keep [rows] (bool).
    Returns [heads, d] in q's dtype."""

    import torch

    kv, rows, d = K.shape
    qg = q.float().view(kv, -1, d)
    scores = torch.einsum("gqd,gkd->gqk", qg, K.float()) * scale
    scores = scores.masked_fill(~keep[None, None, :], -float("inf"))
    out = torch.einsum("gqk,gkd->gqd", torch.softmax(scores, -1), V.float())
    return out.reshape(-1, d).to(q.dtype)


def build(model_dir: Path, device: str = "cuda"):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as Q
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    config = json.loads((model_dir / "config.json").read_text())
    if config.get("model_type") != "fish_omni":
        raise ValueError(f"{model_dir} is not a Drama 3 (fish_omni) checkpoint")
    text = {k: v for k, v in config["text_config"].items() if k not in ("model_type", "architectures", "_name_or_path")}
    if "mlp_layer_types" in text:  # Fish writes "moe"; transformers names a routed block "sparse"
        text["mlp_layer_types"] = ["sparse" if t == "moe" else t for t in text["mlp_layer_types"]]
    tcfg = Qwen3_5MoeTextConfig(**text)
    tcfg._attn_implementation = "sdpa"
    dec = config["audio_decoder_config"]
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {name: safe_open(str(model_dir / name), framework="pt", device="cpu") for name in sorted(set(index.values()))}

    def tensor(name: str):
        return handles[index[name]].get_tensor(name)

    bf16 = torch.bfloat16
    torch.set_grad_enabled(False)

    # ---- the routed experts: FP8 E4M3 + 128x128 block scales, stacked per layer
    def moe_decode(x, idx, wts, wgu, sgu, wd, sd):
        i = idx[0]
        k = i.shape[0]
        E, N2, H = wgu.shape
        _, _, I = wd.shape
        g = wgu[i].float().view(k, N2 // 128, 128, H // 128, 128) * sgu[i][:, :, None, :, None]
        gu = (g.view(k, N2, H) * x.float()).sum(-1)
        act = (F.silu(gu[:, :N2 // 2]) * gu[:, N2 // 2:]).to(bf16).float()
        d = wd[i].float().view(k, H // 128, 128, I // 128, 128) * sd[i][:, :, None, :, None]
        out = (d.view(k, H, I) * act[:, None, :]).sum(-1)
        return (out * wts[0][:, None].float()).sum(0, keepdim=True).to(bf16)

    compiled = torch.compile(moe_decode, dynamic=False) if os.environ.get("DRAMA3_ROCM_COMPILE", "1") != "0" else moe_decode

    class Fp8Experts(nn.Module):
        def __init__(self, wgu, sgu, wd, sd):
            super().__init__()
            self.wgu, self.sgu, self.wd, self.sd = wgu, sgu, wd, sd

        def dense(self, e: int):
            wgu = (self.wgu[e].to(bf16).view(self.wgu.shape[1] // 128, 128, self.wgu.shape[2] // 128, 128)
                   * self.sgu[e][:, None, :, None].to(bf16)).view(self.wgu.shape[1:])
            wd = (self.wd[e].to(bf16).view(self.wd.shape[1] // 128, 128, self.wd.shape[2] // 128, 128)
                  * self.sd[e][:, None, :, None].to(bf16)).view(self.wd.shape[1:])
            return wgu, wd

        def forward(self, hidden, top_k_index, top_k_weights):
            if hidden.shape[0] == 1:
                return compiled(hidden, top_k_index, top_k_weights, self.wgu, self.sgu, self.wd, self.sd)
            out = torch.zeros_like(hidden)
            for e in torch.unique(top_k_index).tolist():
                rows, slot = torch.where(top_k_index == e)
                wgu, wd = self.dense(e)
                gate, up = F.linear(hidden[rows], wgu).chunk(2, dim=-1)
                h = F.linear(F.silu(gate) * up, wd) * top_k_weights[rows, slot, None]
                out.index_add_(0, rows, h.to(out.dtype))
            return out

    started = time.time()
    with torch.device("meta"):
        backbone = Q.Qwen3_5MoeTextModel(tcfg)
    prefix = "model.language_model."
    state = {}
    for name in index:
        if name.startswith(prefix) and ".mlp.experts." not in name:
            value = tensor(name)
            state[name[len(prefix):]] = value.to(device=device, dtype=torch.float32 if name.endswith("A_log") else bf16)
    missing = [k for k in backbone.state_dict() if k not in state and ".mlp.experts." not in k]
    if missing:
        raise ValueError(f"backbone tensors not in the checkpoint: {missing[:6]}")
    experts_gb = 0.0
    for layer in range(tcfg.num_hidden_layers):
        base = f"{prefix}layers.{layer}.mlp.experts."
        E = tcfg.num_experts
        wgu = torch.stack([torch.cat([tensor(f"{base}{e}.gate_proj.weight"), tensor(f"{base}{e}.up_proj.weight")], 0)
                           for e in range(E)]).to(device)
        sgu = torch.stack([torch.cat([tensor(f"{base}{e}.gate_proj.weight_scale_inv"),
                                      tensor(f"{base}{e}.up_proj.weight_scale_inv")], 0) for e in range(E)]).float().to(device)
        wd = torch.stack([tensor(f"{base}{e}.down_proj.weight") for e in range(E)]).to(device)
        sd = torch.stack([tensor(f"{base}{e}.down_proj.weight_scale_inv") for e in range(E)]).float().to(device)
        experts_gb += (wgu.numel() + wd.numel()) / 2 ** 30
        backbone.layers[layer].mlp.experts = Fp8Experts(wgu, sgu, wd, sd)
    backbone.load_state_dict(state, strict=False, assign=True)
    with torch.device(device):
        backbone.rotary_emb = Q.Qwen3_5MoeTextRotaryEmbedding(config=tcfg)
    left = [n for n, p in list(backbone.named_parameters()) + list(backbone.named_buffers()) if p.device.type == "meta"]
    if left:
        raise ValueError(f"backbone tensors left unloaded: {left[:6]}")
    backbone.eval()
    log(f"backbone loaded in {time.time() - started:.0f}s (experts FP8 {experts_gb:.1f} GB)")

    # ---- the codebook tower (TensorFold's model.py, in PyTorch)
    D, heads, kv_heads, head_dim = int(dec["dim"]), int(dec["n_head"]), int(dec["n_local_heads"]), int(dec["head_dim"])
    eps, shared_layers, codebooks = float(dec["norm_eps"]), int(dec["shared_enrichment_layers"]), int(dec["num_codebooks"])
    codebook_size = int(dec["vocab_size"])
    rotary_dim = int(head_dim * float(dec["rotary_percent"]))
    rope_base = float(dec["rope_base"])

    def norm_w(name):  # every tower norm is zero-centred: stored w, applied as 1 + w
        return (tensor(name).float() + 1.0).to(device)

    def mat(name):
        return tensor(name).to(device=device, dtype=bf16)

    def tower_source(i: int) -> str:
        return f"audio_decoder_mtp_shared.layers.{i}." if i < shared_layers else f"audio_decoder_mtp.layers.{i - shared_layers}."

    layers = []
    for i in range(shared_layers + codebooks - 1):
        s = tower_source(i)
        t = s + "transformer_layer."
        layers.append({
            "emb": mat(s + ("semantic_embedding.weight" if i < shared_layers else "codebook_embedding.weight")),
            "enorm": norm_w(s + "enorm.weight"), "hnorm": norm_w(s + "hnorm.weight"), "eh": mat(s + "eh_proj.weight"),
            "final": norm_w(s + "final_layernorm.weight"), "wqkv": mat(t + "attention.wqkv.weight"),
            "wo": mat(t + "attention.wo.weight"), "qn": norm_w(t + "attention.q_norm.weight"),
            "kn": norm_w(t + "attention.k_norm.weight"), "an": norm_w(t + "attention_norm.weight"),
            "fn": norm_w(t + "ffn_norm.weight"),
            "w13": torch.cat([mat(t + "feed_forward.w1.weight"), mat(t + "feed_forward.w3.weight")], 0),
            "w2": mat(t + "feed_forward.w2.weight")})
    heads_w = [mat(f"audio_decoder_mtp.heads.{r}.weight") for r in range(codebooks - 1)]
    cb_emb = mat("audio_decoder.codebook_embeddings.weight")
    lm_head = tensor("lm_head.weight")
    eos, sem_begin, sem_end = int(config["eos_token_id"]), int(config["semantic_start_token_id"]), int(config["semantic_end_token_id"])
    candidates = sorted({eos, *range(sem_begin, sem_end + 1)})
    cand_ids = torch.tensor(candidates, device=device)
    head_rows = lm_head[torch.tensor(candidates)].to(device=device, dtype=bf16)
    del lm_head
    for h in handles.values():
        del h
    eos_index = candidates.index(eos)
    offsets = torch.arange(codebooks, device=device) * codebook_size
    half = rotary_dim // 2
    inv = rope_base ** (-torch.arange(0, half, device=device, dtype=torch.float32) * 2 / rotary_dim)
    ang = torch.arange(16384, device=device, dtype=torch.float32)[:, None] * inv[None]
    rope_cos, rope_sin = ang.cos(), ang.sin()

    def lin(x, w):
        """x @ w.T; one row as a float32 reduction (a Triton kernel once compiled: about 2.5x the bandwidth of
        rocBLAS's matrix-vector product on gfx1151), more rows as a matrix product."""
        if x.shape[-2] == 1:
            return (x.float().unsqueeze(-2) * w.float()).sum(-1).to(x.dtype)
        return F.linear(x, w)

    def rms(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w).to(x.dtype)

    def rope(x, pos):  # x [B, H, L, head_dim]; interleaved pairs on the first rotary_dim dims
        c, s = rope_cos[pos], rope_sin[pos]
        xr = x[..., :rotary_dim].float().unflatten(-1, (half, 2))
        x0, x1 = xr[..., 0], xr[..., 1]
        out = torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).flatten(-2).to(x.dtype)
        return torch.cat([out, x[..., rotary_dim:]], -1)

    def is_semantic(tokens):
        return (tokens >= sem_begin) & (tokens <= sem_end)

    def code_sum(frames, first, end):
        rows = frames[..., 1 + first:1 + end].clamp(0, codebook_size - 1) + offsets[first:end]
        return F.embedding(rows, cb_emb).float().sum(-2)

    class Tower:
        """The tower's key/value caches, static: [1, kv_heads, capacity, head_dim] a layer, rows written at their
        positions and read under a mask, so one compiled step serves every length."""

        def __init__(self, capacity: int):
            self.cap = capacity
            self.k = [torch.zeros(1, kv_heads, capacity, head_dim, device=device, dtype=bf16) for _ in layers]
            self.v = [torch.zeros(1, kv_heads, capacity, head_dim, device=device, dtype=bf16) for _ in layers]
            self.arange = torch.arange(capacity, device=device)

        def layer(self, i, hidden, codes, semantic, extra, pos):
            """hidden [1, L, D]; codes, semantic [1, L]; pos [L] (long, on the device)."""
            p = layers[i]
            B, L, _ = hidden.shape
            emb = F.embedding(codes.clamp(0, codebook_size - 1), p["emb"])
            emb = torch.where(semantic[..., None], emb, torch.zeros_like(emb))
            if extra is not None:
                emb = emb + extra.to(emb.dtype)
            mixed = lin(torch.cat([rms(emb, p["enorm"]), rms(hidden, p["hnorm"])], -1), p["eh"])
            x = rms(mixed, p["an"])
            qkv = lin(x, p["wqkv"])
            qw, kw = heads * head_dim, kv_heads * head_dim
            q = rms(qkv[..., :qw].view(B, L, heads, head_dim), p["qn"]).transpose(1, 2)
            gate = qkv[..., qw:2 * qw]
            k = rms(qkv[..., 2 * qw:2 * qw + kw].view(B, L, kv_heads, head_dim), p["kn"]).transpose(1, 2)
            v = qkv[..., 2 * qw + kw:].view(B, L, kv_heads, head_dim).transpose(1, 2)
            q, k = rope(q, pos), rope(k, pos)
            self.k[i].index_copy_(2, pos, k)
            self.v[i].index_copy_(2, pos, v)
            if L == 1:  # one row: grouped scores by hand (SDPA's masked path was ~3 ms a layer here)
                out = attend_one(q[0, :, 0], self.k[i][0], self.v[i][0], self.arange <= pos[0], head_dim ** -0.5)
                out = out.view(B, L, heads * head_dim) * torch.sigmoid(gate)
            else:
                mask = (self.arange[None, :] <= pos[:, None])[None, None]
                out = F.scaled_dot_product_attention(q, self.k[i], self.v[i], attn_mask=mask, scale=head_dim ** -0.5,
                                                     enable_gqa=True)
                out = out.transpose(1, 2).reshape(B, L, heads * head_dim) * torch.sigmoid(gate)
            h = lin(out, p["wo"]) + mixed
            g, u = lin(rms(h, p["fn"]), p["w13"]).chunk(2, -1)
            return rms(lin(F.silu(g) * u, p["w2"]) + h, p["final"])

    def embed(frames):  # frames [B, L, 11] long
        text = backbone.embed_tokens(frames[..., 0])
        mixed = (text + code_sum(frames, 1, 2).to(text.dtype)) * (1.0 / math.sqrt(2.0))
        return torch.where(is_semantic(frames[..., 0])[..., None], mixed, text)

    def draw(logits, temperature, top_k, top_p, gen, legal=None):
        if legal is not None:
            logits = logits[..., :legal]
        scaled = logits.float() / max(float(temperature), 1e-5)
        k = max(1, min(int(top_k), scaled.shape[-1]))
        values, top = torch.topk(scaled, k, dim=-1)
        cumulative = torch.cumsum(torch.exp(values - torch.logsumexp(scaled, -1, keepdim=True)), -1)
        dropped = cumulative > top_p
        dropped[..., 0] = False
        probs = torch.softmax(values.masked_fill(dropped, -float("inf")), -1)
        choice = torch.multinomial(probs, 1, generator=gen)
        return top.gather(-1, choice)[..., 0]

    class Model:
        pass

    m = Model()
    m.backbone, m.Tower, m.embed, m.draw, m.is_semantic, m.code_sum = backbone, Tower, embed, draw, is_semantic, code_sum
    m.head_rows, m.cand_ids, m.eos, m.eos_index, m.sem_begin = head_rows, cand_ids, eos, eos_index, sem_begin
    m.heads_w, m.shared_layers, m.codebooks, m.codebook_size, m.tcfg = heads_w, shared_layers, codebooks, codebook_size, tcfg
    m.layers = layers
    m.moe_decode = moe_decode
    m.lin = lin
    return m


# ---------------------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, model_dir: Path, device: str = "cuda") -> None:
        import torch
        from tokenizers import Tokenizer

        self.torch = torch
        self.device = device
        began = time.time()
        self.m = build(model_dir, device)
        self.cap = int(os.environ.get("DRAMA3_ROCM_ROWS", 4096))
        self.tower = self.m.Tower(self.cap)
        self.fast = None
        if os.environ.get("DRAMA3_ROCM_FAST", "1") != "0":
            sys.path.insert(0, str(HERE))
            from drama3_rocm_fast import Fast

            self.fast = Fast(self.m, self.cap, device)
            self.fast.tower = self.tower
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.codec = self.load_codec(model_dir)
        self.refs: dict = {}
        torch.cuda.synchronize()
        self.weights_gb = torch.cuda.memory_allocated() / 2 ** 30
        log(f"weights on the device: {self.weights_gb:.1f} GB")
        self.warm()
        self.load_s = time.time() - began

    def load_codec(self, model_dir: Path):
        sys.path.insert(0, str(HERE))
        import drama3_codec as dc

        work = Path(os.environ.get("DRAMA3_ROCM_CODEC_SRC", Path.home() / ".local/opt/tensorfold-studio/drama3-rocm/codec-src"))
        dc.fetch(work)
        dc.converter(work)  # makes the pinned reference modules importable (fishcodec, dac)
        codec = dc.build_codec(str(model_dir), self.device)
        if hasattr(codec, "fold_weight_norm"):
            try:
                codec.fold_weight_norm()
            except Exception as error:  # noqa: BLE001 - the unfolded codec decodes the same
                log(f"codec weight norm not folded: {error}")
        return codec

    def warm(self) -> None:
        began = time.time()
        rows = build_rows("Hello.", [], self.tokenizer, self.m.sem_begin)
        self.generate(rows, 1.0, 30, 0.9, 0, 3, None)
        log(f"warmed up in {time.time() - began:.1f}s")

    # -- one prompt
    def generate(self, rows: np.ndarray, temperature, top_k, top_p, seed, max_frames, stop):
        torch, m = self.torch, self.m
        from transformers.cache_utils import DynamicCache

        dev = self.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        n = int(rows.shape[0])
        frames = torch.from_numpy(rows).to(dev)[None]
        cache = DynamicCache(config=m.tcfg)
        if n + max_frames + 8 > self.cap:
            raise ValueError(f"{n} prompt rows and {max_frames} frames are more than this engine holds ({self.cap} rows)")
        tower = self.tower
        t0 = time.perf_counter()
        out = m.backbone(inputs_embeds=m.embed(frames), cache=cache, use_cache=True)
        hidden = out.last_hidden_state
        if n > 1:
            h = hidden[:, :n - 1]
            cur, nxt = frames[:, :n - 1], frames[:, 1:]
            semantic = m.is_semantic(nxt[..., 0])
            extra = m.code_sum(cur, 2, m.codebooks)
            extra = torch.where(m.is_semantic(cur[..., 0])[..., None], extra, torch.zeros_like(extra))
            pos = torch.arange(n - 1, device=dev)
            for i in range(len(m.layers)):
                book = 0 if i < m.shared_layers else i - m.shared_layers
                h = tower.layer(i, h, nxt[..., 1 + book], semantic, extra if i == 0 else None, pos)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        window = torch.full((1, RAS_WINDOW), -1, dtype=torch.long, device=dev)
        tail = frames[0, -RAS_WINDOW:, 0]
        window[0, RAS_WINDOW - tail.shape[0]:] = tail
        last, frame_in = hidden[:, -1:], frames[:, -1:]
        got, eos_probs, finish = [], [], "length"
        t1 = time.perf_counter()
        first_s = None
        if self.fast is not None:
            return self.fast_frames(cache, n, last, frame_in, window, gen, temperature, top_k, top_p, max_frames, stop,
                                    t0, prefill_s)
        tlen = n - 1
        while True:
            logits = (last[:, -1] @ m.head_rows.T).float()
            first = m.cand_ids[m.draw(logits, temperature, top_k, top_p, gen)]
            again = m.cand_ids[m.draw(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, gen)]
            repeat = (window == first[:, None]).any(-1)
            semantic_first = (first >= m.sem_begin) & (first < m.sem_begin + m.codebook_size)
            main = torch.where(repeat & semantic_first, again, first)
            p_eos = torch.softmax(logits / max(float(temperature), 1e-5), -1)[:, m.eos_index]
            code0 = (main - m.sem_begin).clamp(0, m.codebook_size - 1)
            pos = torch.full((1,), tlen, device=dev, dtype=torch.long)
            semantic = m.is_semantic(main)[:, None]
            extra = m.code_sum(frame_in, 2, m.codebooks)
            extra = torch.where(m.is_semantic(frame_in[..., 0])[..., None], extra, torch.zeros_like(extra))
            h = last
            for i in range(m.shared_layers):
                h = tower.layer(i, h, code0[:, None], semantic, extra if i == 0 else None, pos)
            codes = [code0]
            for r, head in enumerate(m.heads_w):
                h = tower.layer(m.shared_layers + r, h, codes[-1][:, None], semantic, None, pos)
                codes.append(m.draw((h[:, -1] @ head.T).float(), temperature, top_k, top_p, gen, legal=RESIDUAL_CODES))
            tlen += 1
            frame = torch.stack([main, *codes], -1)[:, None]  # [1, 1, 11]
            value = frame[0, 0].cpu().numpy()
            pe = float(p_eos[0])
            if first_s is None:
                first_s = time.perf_counter() - t0
            if int(value[0]) == m.eos:
                finish = "stop"
                break
            got.append(value)
            eos_probs.append(pe)
            if stop is not None and stop(len(got), pe):
                finish = "stop_rule"
                break
            if len(got) >= max_frames:
                break
            window = torch.cat([window[:, 1:], main[:, None]], 1)
            out = m.backbone(inputs_embeds=m.embed(frame), cache=cache, use_cache=True)
            last, frame_in = out.last_hidden_state, frame
        decode_s = time.perf_counter() - t1
        result = np.stack(got).astype(np.int64) if got else np.zeros((0, m.codebooks + 1), dtype=np.int64)
        return {"frames": result, "finish": finish, "prefill_s": prefill_s, "decode_s": decode_s,
                "first_s": first_s or 0.0, "prompt_rows": n}

    def fast_frames(self, cache, n, last, frame_in, window, gen, temperature, top_k, top_p, max_frames, stop, t0, prefill_s):
        torch, m, f = self.torch, self.m, self.fast
        f.prime(cache, self.tower)
        del cache
        if getattr(f, "top_k", None) != int(top_k):
            began = time.time()
            f.setup(int(top_k))
            log(f"frame step compiled and captured for top_k {top_k} in {time.time() - began:.1f}s")
        s = f.s
        s["h"].copy_(last)
        s["frame_in"].copy_(frame_in)
        s["window"].copy_(window)
        s["bpos"].fill_(n)
        s["tpos"].fill_(n - 1)
        s["temp"].fill_(float(temperature))
        s["top_p"].fill_(float(top_p))
        got, eos_probs, finish, first_s = [], [], "length", None
        t1 = time.perf_counter()
        while True:
            s["nm"].uniform_(generator=gen)
            s["nc"].uniform_(generator=gen)
            frame, h2, window2, p_eos = f.step()
            value = frame[0, 0].cpu().numpy()
            pe = float(p_eos[0])
            if first_s is None:
                first_s = time.perf_counter() - t0
            if int(value[0]) == m.eos:
                finish = "stop"
                break
            got.append(value)
            eos_probs.append(pe)
            if stop is not None and stop(len(got), pe):
                finish = "stop_rule"
                break
            if len(got) >= max_frames:
                break
            s["h"].copy_(h2)
            s["frame_in"].copy_(frame)
            s["window"].copy_(window2)
            s["bpos"].add_(1)
            s["tpos"].add_(1)
        decode_s = time.perf_counter() - t1
        result = np.stack(got).astype(np.int64) if got else np.zeros((0, m.codebooks + 1), dtype=np.int64)
        return {"frames": result, "finish": finish, "prefill_s": prefill_s, "decode_s": decode_s,
                "first_s": first_s or 0.0, "prompt_rows": n}

    # -- audio
    def decode(self, frames: np.ndarray) -> np.ndarray:
        torch = self.torch
        if len(frames) == 0:
            return np.zeros(0, dtype=np.float32)
        codes = torch.from_numpy(np.ascontiguousarray(frames[:, 1:].T)).to(self.device)[None]
        with torch.backends.cudnn.flags(enabled=False):  # MIOpen's solver search took ~100 s a new length
            audio = self.codec.from_indices(codes.clone())
        return audio[0, 0].float().cpu().numpy()

    def reference(self, path: str, text: str):
        key = (path, os.path.getmtime(path))
        if key not in self.refs:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "44100", "-f", "f32le", "-"],
                                 capture_output=True, check=True).stdout
            audio = self.torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).to(self.device)[None]
            with self.torch.backends.cudnn.flags(enabled=False):
                codes, _ = self.codec.encode(audio)
            self.refs = {key: codes[0].cpu().numpy().astype(np.int64)}
        return (text, self.refs[key])

    def take(self, request: dict) -> dict:
        torch = self.torch
        began = time.time()
        torch.cuda.reset_peak_memory_stats()
        text = turns_on_lines(str(request["text"]).strip(WHITE_SPACE))
        if not text:
            raise ValueError("text must not be empty")
        refs, encode_ms = [], 0
        if request.get("ref_audio"):
            t = time.time()
            refs.append(self.reference(str(request["ref_audio"]), str(request.get("ref_text") or "").strip() or "..."))
            encode_ms = int((time.time() - t) * 1000)
        rows = build_rows(text, refs, self.tokenizer, self.m.sem_begin)
        chars = spoken_chars(text)
        cap = int(4 * chars + 5 * FRAME_RATE)
        if request.get("max_frames"):
            cap = min(cap, int(request["max_frames"]))
        stop = StopRule(min_frames=int(0.55 * chars))
        t_gen = time.time() - began  # the reference's encoding and the prompt, before the backbone's prefill
        result = self.generate(rows, float(request.get("temperature", 1.0)), int(request.get("top_k", 30)),
                               float(request.get("top_p", 0.9)), int(request.get("seed", 0)), cap, stop)
        frames = result["frames"]
        if result["finish"] == "stop_rule" and stop.cut_frames is not None:
            frames = frames[:stop.cut_frames]
        audio = self.decode(frames)
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        if request.get("wav"):
            with wave.open(str(request["wav"]), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(44100)
                w.writeframes(pcm16.tobytes())
        if request.get("pcm") and request["pcm"] != "-":
            Path(request["pcm"]).write_bytes(pcm16.tobytes())
        total = time.time() - began
        audio_s = len(audio) / 44100
        return {"ok": True, "id": request.get("id"), "frames": int(len(frames)), "eos": result["finish"] == "stop",
                "audio_s": round(audio_s, 3), "prompt_rows": result["prompt_rows"],
                "ref_frames": int(refs[0][1].shape[1]) if refs else 0, "encode_ms": encode_ms,
                "prefill_ms": int(result["prefill_s"] * 1000), "first_audio_ms": int(total * 1000),
                "first_frame_ms": int((t_gen + result["first_s"]) * 1000),
                "total_ms": int(total * 1000), "fps": round(len(result["frames"]) / max(result["decode_s"], 1e-9), 2),
                "rtf": round(total / audio_s, 3) if audio_s else None, "wav": request.get("wav"), "pcm": request.get("pcm"),
                "stream": False, "chunks": 1, "finish": [result["finish"]],
                "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}


class StopRule:
    """TensorFold's model-side end signal (generate.py StopRule): a candidate end at p(EOS) >= 0.1 past 0.55 frames a
    character; a take still going 64 frames later is stopped and cut 14 frames after the candidate."""

    def __init__(self, min_frames: int) -> None:
        self.min_frames, self.hold_from = min_frames, None

    def __call__(self, frames: int, p_eos: float) -> bool:
        if self.hold_from is None and frames >= self.min_frames and p_eos >= 0.1:
            self.hold_from = frames - 1
        return self.hold_from is not None and frames - self.hold_from > 64

    @property
    def cut_frames(self):
        return None if self.hold_from is None else self.hold_from + 14


def serve(engine: Engine) -> int:
    say({"ready": True, "engine": ENGINE, "load_s": round(engine.load_s, 1), "verify": False, "stream": False,
         "ref_text_optional": False, "weights_gb": round(engine.weights_gb, 1)})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            say({"ok": False, "error": "bad json"})
            continue
        try:
            say(engine.take(request))
        except Exception as error:  # noqa: BLE001 - one bad take never ends the server
            log(f"take failed: {type(error).__name__}: {error}")
            say({"ok": False, "error": f"{type(error).__name__}: {error}"[:500], "id": request.get("id")})
        finally:
            engine.torch.cuda.empty_cache()
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="drama3_rocm.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=os.environ.get("DRAMA3_CUDA_MODEL", str(Path.home() / "models" / "drama-3")))
    parser.add_argument("--codec", default=None, help="accepted for the CUDA engine's command line; unused (codec.pth is read)")
    parser.add_argument("--serve", default=None)
    parser.add_argument("--text", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ref-audio", default=None)
    parser.add_argument("--ref-text", default=None)
    args = parser.parse_args(argv)
    try:
        engine = Engine(Path(args.model).expanduser())
    except Exception as error:  # noqa: BLE001
        say({"ok": False, "error": f"load failed: {type(error).__name__}: {error}"[:500]})
        raise
    if args.serve:
        return serve(engine)
    answer = engine.take({"text": args.text or "Hello there.", "wav": args.out or "drama3-rocm.wav", "seed": args.seed,
                          "ref_audio": args.ref_audio, "ref_text": args.ref_text})
    print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
