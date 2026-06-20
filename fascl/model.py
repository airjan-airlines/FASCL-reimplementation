import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fascl.config import FASCLConfig


class PatchEmbedding(nn.Module):
    def __init__(self, cfg: FASCLConfig):
        super().__init__()
        self.proj = nn.Conv1d(
            in_channels=cfg.F,
            out_channels=cfg.d_model,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
            bias=False,
        )
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, cfg: FASCLConfig):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, cfg.n_tokens, cfg.d_model) * 0.02
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: FASCLConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.d_head = cfg.d_model // cfg.n_heads
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model * 3, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.scale = self.d_head ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.out(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, cfg: FASCLConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ffn, bias=False),
            nn.GELU(),
            nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity(),
            nn.Linear(cfg.d_ffn, cfg.d_model, bias=False),
            nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: FASCLConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class FASCLEncoder(nn.Module):
    def __init__(self, cfg: FASCLConfig):
        super().__init__()
        self.cfg = cfg

        self.patch_embed = PatchEmbedding(cfg)
        self.pos_encoding = PositionalEncoding(cfg)
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg) for _ in range(cfg.n_blocks)
        ])
        self.norm = nn.LayerNorm(cfg.d_model)

        self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.trunc_normal_(p, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self.pos_encoding(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        z = x[:, 1:].mean(dim=1)
        return z

    def encode_batch(self, x: torch.Tensor) -> torch.Tensor:
        z = self.forward(x)
        return F.normalize(z, p=2, dim=1)
