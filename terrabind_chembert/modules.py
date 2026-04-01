from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class PairBiasAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.bias_proj = nn.Linear(dim, heads)
        self.dropout = nn.Dropout(dropout)

    def forward(self, pair: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        bsz, n_rows, n_cols, dim = pair.shape
        x = self.norm(pair)
        qkv = self.qkv(x).view(bsz, n_rows, n_cols, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)
        logits = torch.einsum("brchd,brshd->brhcs", q, k) * self.scale
        bias = self.bias_proj(x).permute(0, 1, 3, 2).unsqueeze(-2)
        logits = logits + bias
        if mask is not None:
            attn_mask = mask[:, None, None, None, :]
            logits = logits.masked_fill(~attn_mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        weights = self.dropout(weights)
        out = torch.einsum("brhcs,brshd->brchd", weights, v).reshape(bsz, n_rows, n_cols, dim)
        return self.out(out)


class PairTransition(nn.Module):
    def __init__(self, dim: int, multiplier: int, dropout: float) -> None:
        super().__init__()
        hidden = dim * multiplier
        self.norm = nn.LayerNorm(dim)
        self.mlp = MLP(dim, hidden, dim, dropout)

    def forward(self, pair: Tensor) -> Tensor:
        return self.mlp(self.norm(pair))


class PairformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, transition_multiplier: int, dropout: float) -> None:
        super().__init__()
        self.row_attention = PairBiasAttention(dim=dim, heads=heads, dropout=dropout)
        self.col_attention = PairBiasAttention(dim=dim, heads=heads, dropout=dropout)
        self.transition = PairTransition(dim=dim, multiplier=transition_multiplier, dropout=dropout)

    def forward(self, pair: Tensor, row_mask: Optional[Tensor] = None, col_mask: Optional[Tensor] = None) -> Tensor:
        pair = pair + self.row_attention(pair, mask=col_mask)
        pair = pair.transpose(1, 2)
        pair = pair + self.col_attention(pair, mask=row_mask)
        pair = pair.transpose(1, 2)
        pair = pair + self.transition(pair)
        return pair


class Pairformer(nn.Module):
    def __init__(self, dim: int, layers: int, heads: int, transition_multiplier: int, dropout: float) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                PairformerBlock(
                    dim=dim,
                    heads=heads,
                    transition_multiplier=transition_multiplier,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, pair: Tensor, row_mask: Optional[Tensor] = None, col_mask: Optional[Tensor] = None) -> Tensor:
        for block in self.blocks:
            pair = block(pair, row_mask=row_mask, col_mask=col_mask)
        return self.norm(pair)


@dataclass
class DistogramOutput:
    logits: Tensor
    bin_edges: Tensor
