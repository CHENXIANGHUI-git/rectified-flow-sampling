from __future__ import annotations

import os
# 缓解显存碎片化（见 PyTorch OOM 提示）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 架构常量（与 checkpoint 一致）
# ---------------------------------------------------------------------------
IMG_SIZE = 256
LATENT_SIZE = 32
LATENT_CH = 4
PATCH = 2
NUM_TOKENS = (LATENT_SIZE // PATCH) ** 2
D_MODEL = 576
DEPTH = 14
N_HEADS = 9
MLP_RATIO = 4.0
D_CTX = 768
MAX_CTX_LEN = 128
T5_NAME = "google/flan-t5-base"
VAE_NAME = "stabilityai/sd-vae-ft-mse"
VAE_SCALE = 0.18215
HF_REPO = "SupraLabs/Supra2-IMG"
CKPT_PATH = "models/supra2/model_final_ema.pt"


def log(msg):
    print(msg, flush=True)


# ===========================================================================
# 模型（从官方 inference.py 复制）
# ===========================================================================
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )

    def _sinusoidal(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None] * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb

    def forward(self, t):
        return self.mlp(self._sinusoidal(t))


class Attention(nn.Module):
    def __init__(self, dim, n_heads, ctx_dim=None):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.is_self = ctx_dim is None
        if self.is_self:
            self.qkv = nn.Linear(dim, dim * 3, bias=True)
        else:
            self.q = nn.Linear(dim, dim, bias=True)
            self.kv = nn.Linear(ctx_dim, dim * 2, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, ctx=None, ctx_mask=None):
        B, N, C = x.shape
        if self.is_self:
            qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
            q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        else:
            M = ctx.shape[1]
            q = self.q(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            kv = self.kv(ctx).view(B, M, 2, self.n_heads, self.head_dim)
            k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        attn_mask = None
        if ctx_mask is not None:
            attn_mask = ctx_mask.bool()[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class DiTBlock(nn.Module):
    def __init__(self, dim, n_heads, ctx_dim, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(dim, n_heads)
        self.norm_ca = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = Attention(dim, n_heads, ctx_dim=dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def forward(self, x, c, ctx, ctx_mask):
        shift_sa, scale_sa, gate_sa, shift_mlp, scale_mlp, gate_mlp = self.adaln(c).chunk(6, dim=1)
        x = x + gate_sa.unsqueeze(1) * self.self_attn(modulate(self.norm1(x), shift_sa, scale_sa))
        x = x + self.cross_attn(self.norm_ca(x), ctx=ctx, ctx_mask=ctx_mask)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, dim, out_ch):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, out_ch, bias=True)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))

    def forward(self, x, c):
        shift, scale = self.adaln(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm(x), shift, scale))


class SupraDiT(nn.Module):
    def __init__(self, latent_ch=LATENT_CH, d_model=D_MODEL, depth=DEPTH,
                 n_heads=N_HEADS, ctx_dim=D_CTX, mlp_ratio=MLP_RATIO, num_tokens=NUM_TOKENS):
        super().__init__()
        self.num_tokens = num_tokens
        self.patch = PATCH
        self.x_embed = nn.Linear(latent_ch * PATCH * PATCH, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, d_model))
        self.t_embed = TimestepEmbedder(d_model)
        self.ctx_proj = nn.Linear(ctx_dim, d_model)
        self.blocks = nn.ModuleList([DiTBlock(d_model, n_heads, d_model, mlp_ratio) for _ in range(depth)])
        self.final = FinalLayer(d_model, latent_ch * PATCH * PATCH)

    def forward(self, z, t, ctx, ctx_mask=None):
        B, C, H, W = z.shape
        P = self.patch
        h, w = H // P, W // P
        x = z.view(B, C, h, P, w, P).permute(0, 2, 4, 1, 3, 5).reshape(B, h * w, C * P * P)
        x = self.x_embed(x) + self.pos_embed
        c = self.t_embed(t)
        ctx = self.ctx_proj(ctx)
        for blk in self.blocks:
            x = blk(x, c, ctx, ctx_mask)
        x = self.final(x, c)
        return x.view(B, h, w, C, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)


# ===========================================================================
# 采样器：三种 ODE 求解器
# ===========================================================================
def velocity_fn(model, z, t, ctx, cmask, cfg, uncond_ctx, uncond_mask, use_cfg, use_amp):
    """CFG 速度场 v(z, t)。"""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        if use_cfg:
            v_both = model(torch.cat([z, z], 0), torch.cat([t, t], 0),
                           torch.cat([ctx, uncond_ctx], 0), torch.cat([cmask, uncond_mask], 0))
            v_cond, v_uncond = v_both.float().chunk(2, 0)
            v = v_uncond + cfg * (v_cond - v_uncond)
        else:
            v = model(z, t, ctx, cmask).float()
    return v


def load_model_and_encoders(device):
    from transformers import AutoTokenizer, T5EncoderModel
    from diffusers import AutoencoderKL

    log("[model] building SupraDiT ...")
    model = SupraDiT().to(device).eval()
    log(f"[model] {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

    log(f"[model] loading {CKPT_PATH} ...")
    state = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    cfg = state.get("config", {}) if isinstance(state, dict) else {}
    weights = state["ema"] if "ema" in state else state.get("model", state)
    model.load_state_dict(weights, strict=True)
    ctx_len = int(cfg.get("ctx_len", MAX_CTX_LEN))

    log(f"[text] loading {T5_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(T5_NAME)
    text_model = T5EncoderModel.from_pretrained(T5_NAME).to(device).eval()

    log(f"[vae] loading {VAE_NAME} ...")
    vae = AutoencoderKL.from_pretrained(VAE_NAME).to(device).eval()

    return model, tokenizer, text_model, vae, cfg, ctx_len


def encode_prompt(tokenizer, text_model, prompt, ctx_len, device, use_amp):
    tok = tokenizer([prompt], padding="max_length", truncation=True,
                    max_length=ctx_len, return_tensors="pt").to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        ctx = text_model(**tok).last_hidden_state.float()
    return ctx, tok["attention_mask"].float()



