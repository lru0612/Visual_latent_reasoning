"""
Spatial Imagination Block (SIB) — core module for Visual Latent Reasoning.

Replaces the sequential 1-D latent-token paradigm (e.g. Coconut / 3DThinker)
with a **parallel 2-D spatial query grid** that iteratively refines through
self-attention (intra-spatial) and cross-attention (to MLLM visual tokens).

The refined queries are:
  1. projected into the video-DiT feature space for alignment training, and
  2. injected back into the MLLM token sequence for downstream reasoning.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialRefinementLayer(nn.Module):
    """One round of spatial refinement: self-attn → cross-attn → FFN."""

    def __init__(self, hidden_dim: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True,
        )
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ff_mult),
            nn.GELU(),
            nn.Linear(hidden_dim * ff_mult, hidden_dim),
        )
        self.norm_sa = nn.RMSNorm(hidden_dim)
        self.norm_ca = nn.RMSNorm(hidden_dim)
        self.norm_ff = nn.RMSNorm(hidden_dim)

        self.gate_sa = nn.Parameter(torch.zeros(1))
        self.gate_ca = nn.Parameter(torch.zeros(1))
        self.gate_ff = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        queries: torch.Tensor,
        visual_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            queries:       [B, N_q, D]
            visual_tokens: [B, N_vis, D]
        Returns:
            refined queries [B, N_q, D]
        """
        normed = self.norm_sa(queries)
        sa_out, _ = self.self_attn(normed, normed, normed)
        queries = queries + self.gate_sa.tanh() * sa_out

        normed = self.norm_ca(queries)
        ca_out, _ = self.cross_attn(normed, visual_tokens, visual_tokens)
        queries = queries + self.gate_ca.tanh() * ca_out

        normed = self.norm_ff(queries)
        ff_out = self.ffn(normed)
        queries = queries + self.gate_ff.tanh() * ff_out

        return queries


class SpatialImaginationBlock(nn.Module):
    """
    Spatial Imagination Block with optional flow-guided iterative refinement.

    Parameters
    ----------
    hidden_dim : int
        Must match both the MLLM and the video-DiT hidden size (4096).
    n_queries : int
        Number of spatial queries (default 64 → 8×8 grid).
    n_rounds : int
        Number of iterative refinement rounds.
    n_heads : int
        Attention heads inside each refinement layer.
    flow_guided : bool
        If True, produce per-round aligned outputs for multi-timestep
        flow-matching alignment (Sec 3.3 of plan).
    """

    def __init__(
        self,
        hidden_dim: int = 4096,
        n_queries: int = 64,
        n_rounds: int = 4,
        n_heads: int = 16,
        ff_mult: int = 4,
        dropout: float = 0.0,
        flow_guided: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_queries = n_queries
        self.n_rounds = n_rounds
        self.flow_guided = flow_guided

        self.spatial_queries = nn.Parameter(
            torch.randn(n_queries, hidden_dim) * (1.0 / math.sqrt(hidden_dim))
        )

        self.refinement_rounds = nn.ModuleList([
            SpatialRefinementLayer(hidden_dim, n_heads, ff_mult, dropout)
            for _ in range(n_rounds)
        ])

        self.align_projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.inject_projector = nn.Linear(hidden_dim, hidden_dim)

        if flow_guided:
            self.round_align_projectors = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(n_rounds)
            ])

    def forward(
        self,
        visual_tokens: torch.Tensor,
        dit_features: Optional[torch.Tensor] = None,
        dit_features_multistep: Optional[list[torch.Tensor]] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            visual_tokens:  [B, N_vis, D] — output of MLLM vision encoder.
            dit_features:   [B, N_dit, D] — pre-computed DiT features at t=0
                            (used only during training for alignment loss).
            dit_features_multistep:
                            list of K tensors [B, N_dit, D] at different
                            timesteps, ordered from t=1 → t=0 (flow-guided).

        Returns:
            dict with keys:
              "inject"       — [B, N_q, D]  tokens to inject into MLLM sequence
              "aligned"      — [B, N_q, D]  projected for alignment with DiT
              "align_loss"   — scalar, only if dit_features is provided
              "round_losses" — list of per-round losses (flow-guided only)
        """
        B = visual_tokens.shape[0]
        Q = self.spatial_queries.unsqueeze(0).expand(B, -1, -1)

        round_outputs: list[torch.Tensor] = []

        for i, layer in enumerate(self.refinement_rounds):
            Q = layer(Q, visual_tokens)
            if self.flow_guided:
                round_outputs.append(Q)

        Q_aligned = self.align_projector(Q)
        Q_inject = self.inject_projector(Q)

        result: dict[str, torch.Tensor] = {
            "inject": Q_inject,
            "aligned": Q_aligned,
        }

        if dit_features is not None:
            target = dit_features
            if target.shape[1] != Q_aligned.shape[1]:
                target = F.adaptive_avg_pool1d(
                    target.transpose(1, 2), Q_aligned.shape[1]
                ).transpose(1, 2)
            align_loss = F.mse_loss(Q_aligned, target.detach())
            result["align_loss"] = align_loss

        if self.flow_guided and dit_features_multistep is not None:
            round_losses = []
            for k, (Q_k, proj_k) in enumerate(
                zip(round_outputs, self.round_align_projectors)
            ):
                Q_k_proj = proj_k(Q_k)
                target_k = dit_features_multistep[k]
                if target_k.shape[1] != Q_k_proj.shape[1]:
                    target_k = F.adaptive_avg_pool1d(
                        target_k.transpose(1, 2), Q_k_proj.shape[1]
                    ).transpose(1, 2)
                round_losses.append(F.mse_loss(Q_k_proj, target_k.detach()))
            result["round_losses"] = round_losses

        return result

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if not trainable_only or p.requires_grad
        )
