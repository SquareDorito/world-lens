"""Temporally causal, spatially parallel discrete World Model Transformer.

Sequence layout for history_len = H (default H=3) and grid_size = 8 (64 patches/frame):
    [F_{t-H+1}(64), A_{t-H+1}(1), ..., F_t(64), A_t(1), Q_next(64)]

All 64 spatial logits of frame_{t+1} are predicted in ONE forward pass (< 15ms on M1 MPS),
giving crisp simultaneous full-frame Logit Lens projections at every intermediate layer.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.lora import LoRALinear


@dataclass
class WorldModelConfig:
    vocab_size: int = 256
    num_actions: int = 4
    history_len: int = 3
    grid_size: int = 8
    n_layers: int = 6
    n_heads: int = 4
    d_model: int = 192
    d_ff: int = 768
    dropout: float = 0.05

    @property
    def patches_per_frame(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def step_tokens(self) -> int:
        return self.patches_per_frame + 1  # 64 patches + 1 action

    @property
    def history_tokens(self) -> int:
        return self.history_len * self.step_tokens

    @property
    def seq_len(self) -> int:
        return self.history_tokens + self.patches_per_frame

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class WorldModelOutput:
    logits: torch.Tensor  # (B, 64, vocab_size)
    # Populated only when capture_trace=True (zero overhead otherwise)
    attn_weights: Optional[List[torch.Tensor]] = None  # len=n_layers, each (B, H, L, L)
    next_residuals: Optional[List[torch.Tensor]] = None  # len=n_layers, each (B, 64, d_model)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.q_proj = LoRALinear(d_model, d_model, bias=False)
        self.k_proj = LoRALinear(d_model, d_model, bias=False)
        self.v_proj = LoRALinear(d_model, d_model, bias=False)
        self.o_proj = LoRALinear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        alpha: float | torch.Tensor = 0.0,
        capture_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, l, d = x.shape
        q = self.q_proj(x, alpha=alpha).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x, alpha=alpha).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x, alpha=alpha).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)

        if not capture_attn:
            drop_p = self.dropout if self.training else 0.0
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
            attn_probs = None
        else:
            scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            scores = scores.masked_fill(~attn_mask, float("-inf"))
            attn_probs = F.softmax(scores, dim=-1)
            y = attn_probs @ v

        y = y.transpose(1, 2).contiguous().view(b, l, d)
        out = self.o_proj(y, alpha=alpha)
        return out, attn_probs


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.fc1 = LoRALinear(d_model, d_ff, bias=True)
        self.fc2 = LoRALinear(d_ff, d_model, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, alpha: float | torch.Tensor = 0.0) -> torch.Tensor:
        h = F.gelu(self.fc1(x, alpha=alpha))
        h = self.drop(h)
        return self.fc2(h, alpha=alpha)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout)
        self.drop1 = nn.Dropout(cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        self.drop2 = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        alpha: float | torch.Tensor = 0.0,
        capture_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_probs = self.attn(self.ln1(x), attn_mask, alpha=alpha, capture_attn=capture_attn)
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.mlp(self.ln2(x), alpha=alpha))
        return x, attn_probs


def build_spatiotemporal_mask(cfg: WorldModelConfig) -> torch.Tensor:
    """Boolean attention mask (L, L) where True = allowed to attend.

    - Within each history step k: frame_k patches attend bidirectionally to frame_k
      and causally to all previous frames/actions (< k).
    - Action A_k attends to frame_k and all previous frames/actions (<= k).
    - Next-frame queries Q_next attend to all history tokens and bidirectionally to Q_next.
    """
    l = cfg.seq_len
    s = cfg.step_tokens
    p = cfg.patches_per_frame
    mask = torch.zeros((l, l), dtype=torch.bool)

    for k in range(cfg.history_len):
        f_start = k * s
        f_end = f_start + p
        a_pos = f_end
        # Frame k patches attend to everything up through end of frame k (not future A_k)
        mask[f_start:f_end, :f_end] = True
        # Action k attends to everything up through A_k
        mask[a_pos, : a_pos + 1] = True

    # Next-frame queries attend to entire history + each other
    q_start = cfg.history_tokens
    mask[q_start:, :] = True
    return mask


class WorldModelTransformer(nn.Module):
    def __init__(self, cfg: WorldModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or WorldModelConfig()
        c = self.cfg
        d = c.d_model

        self.tok_emb = nn.Embedding(c.vocab_size, d)
        self.act_emb = nn.Embedding(c.num_actions, d)
        self.next_query_emb = nn.Parameter(torch.randn(1, c.patches_per_frame, d) * 0.02)

        self.row_emb = nn.Embedding(c.grid_size, d)
        self.col_emb = nn.Embedding(c.grid_size, d)
        self.time_emb = nn.Embedding(c.history_len + 1, d)  # 0..H-1 history, H = next

        self.emb_drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, c.vocab_size, bias=False)

        # Precompute spatial coordinate grids & attention mask as buffers
        rows = torch.arange(c.grid_size).unsqueeze(1).expand(c.grid_size, c.grid_size).reshape(-1)
        cols = torch.arange(c.grid_size).unsqueeze(0).expand(c.grid_size, c.grid_size).reshape(-1)
        self.register_buffer("patch_rows", rows, persistent=False)
        self.register_buffer("patch_cols", cols, persistent=False)
        self.register_buffer("attn_mask", build_spatiotemporal_mask(c), persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def unembed(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply final LayerNorm + unembedding head (used both at output and for Logit Lens)."""
        return self.lm_head(self.ln_f(hidden))

    def frame_token_slice(self, frame_offset: int) -> slice:
        """Return token index slice in [0..L) for history frame offset 0..H-1 (H-1 is frame t)."""
        start = frame_offset * self.cfg.step_tokens
        return slice(start, start + self.cfg.patches_per_frame)

    def action_token_index(self, frame_offset: int) -> int:
        """Return token index for action at history frame offset 0..H-1 (H-1 is action_t)."""
        return frame_offset * self.cfg.step_tokens + self.cfg.patches_per_frame

    def next_query_slice(self) -> slice:
        return slice(self.cfg.history_tokens, self.cfg.seq_len)

    def forward(
        self,
        hist_tokens: torch.Tensor,  # (B, H, 8, 8) or (B, H, 64)
        hist_actions: torch.Tensor,  # (B, H)
        alpha: float | torch.Tensor = 0.0,
        capture_trace: bool = False,
    ) -> WorldModelOutput:
        c = self.cfg
        b = hist_tokens.shape[0]
        device = hist_tokens.device

        if hist_tokens.ndim == 4:
            hist_tokens = hist_tokens.reshape(b, c.history_len, c.patches_per_frame)

        spatial_pos = self.row_emb(self.patch_rows) + self.col_emb(self.patch_cols)  # (64, d)

        parts: List[torch.Tensor] = []
        for k in range(c.history_len):
            t_vec = self.time_emb(torch.tensor(k, device=device))  # (d,)
            f_emb = self.tok_emb(hist_tokens[:, k, :].long()) + spatial_pos.unsqueeze(0) + t_vec
            a_emb = (self.act_emb(hist_actions[:, k].long()) + t_vec).unsqueeze(1)
            parts.append(f_emb)
            parts.append(a_emb)

        t_next = self.time_emb(torch.tensor(c.history_len, device=device))
        q_next = self.next_query_emb.expand(b, -1, -1) + spatial_pos.unsqueeze(0) + t_next
        parts.append(q_next)

        x = self.emb_drop(torch.cat(parts, dim=1))  # (B, L, d)

        attn_list: Optional[List[torch.Tensor]] = [] if capture_trace else None
        res_list: Optional[List[torch.Tensor]] = [] if capture_trace else None
        q_slice = self.next_query_slice()

        for blk in self.blocks:
            x, attn_probs = blk(x, self.attn_mask, alpha=alpha, capture_attn=capture_trace)
            if capture_trace:
                assert attn_list is not None and res_list is not None and attn_probs is not None
                attn_list.append(attn_probs)
                res_list.append(x[:, q_slice, :])

        logits = self.unembed(x[:, q_slice, :])  # (B, 64, vocab_size)
        return WorldModelOutput(
            logits=logits,
            attn_weights=attn_list,
            next_residuals=res_list,
        )


def load_world_model(
    checkpoint_path: str,
    device: torch.device,
) -> WorldModelTransformer:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = WorldModelConfig(**ckpt["config"])
    model = WorldModelTransformer(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
