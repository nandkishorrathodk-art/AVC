"""STP-GUI inspired Visual State Transition Model (Inverse + Forward Dynamics).

Opt-in research module implementing the joint transition-learning objective from
``STP-GUI`` (arXiv:2607.24112) without shortcuts or future-state leakage:
- **Shared state encoder** ``E(s_t) -> z_t`` (Pure-RGB features only).
- **Forward dynamics head** ``F(z_t, a_t) -> (pred_delta_z, pred_change_logit)``:
  trains ``E`` to understand how every OS primitive transforms desktop pixels.
- **Inverse dynamics head** ``I(z_t, z_{t+1}) -> a_t_logits``:
  auxiliary pretraining objective ONLY (uses ``s_{t+1}`` purely during training /
  offline transition audit to sharpen rare-action discrimination from pixel deltas).
- **Causal policy head** ``P(z_t, ctx_t) -> a_t_logits``:
  strictly causal at inference time (never reads ``s_{t+1}``!).

Never silently substitutes Inverse Dynamics predictions for live causal policy metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class STPLossOutput:
    total_loss: torch.Tensor
    policy_ce: torch.Tensor
    inverse_ce: torch.Tensor
    forward_mse: torch.Tensor
    change_bce: torch.Tensor


class STPTransitionModel(nn.Module):
    """Joint causal policy + forward/inverse visual state transition network."""

    def __init__(
        self,
        *,
        state_dim: int,
        ctx_dim: int = 0,
        num_actions: int = 10,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if state_dim < 1 or latent_dim < 8 or num_actions < 2:
            raise ValueError("Invalid STPTransitionModel dimensions")
        self.state_dim = int(state_dim)
        self.ctx_dim = max(0, int(ctx_dim))
        self.num_actions = int(num_actions)
        self.latent_dim = int(latent_dim)

        self.encoder = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )
        self.action_embed = nn.Embedding(self.num_actions, 32)

        # Strictly causal policy head: reads ONLY current latent z_t + causal context.
        self.policy_head = nn.Sequential(
            nn.Linear(self.latent_dim + self.ctx_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_actions),
        )

        # Forward dynamics head: predicts latent delta z_{t+1} - z_t and change probability.
        self.forward_head = nn.Sequential(
            nn.Linear(self.latent_dim + 32, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.latent_dim),
        )
        self.change_head = nn.Sequential(
            nn.Linear(self.latent_dim + 32, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Auxiliary inverse dynamics head: offline training only (sees z_t, z_{t+1}, delta).
        self.inverse_head = nn.Sequential(
            nn.Linear(self.latent_dim * 3 + self.ctx_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_actions),
        )

    def encode(self, state_t: torch.Tensor) -> torch.Tensor:
        return self.encoder(state_t)

    def predict_causal_action(
        self,
        state_t: torch.Tensor,
        ctx_t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Strictly causal inference: never touches ``state_next``."""
        z_t = self.encode(state_t)
        inp = torch.cat([z_t, ctx_t], dim=-1) if (ctx_t is not None and self.ctx_dim > 0) else z_t
        logits = self.policy_head(inp)
        return {"z_t": z_t, "policy_logits": logits}

    def forward(
        self,
        state_t: torch.Tensor,
        state_next: Optional[torch.Tensor] = None,
        action_targets: Optional[torch.Tensor] = None,
        ctx_t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        causal = self.predict_causal_action(state_t, ctx_t=ctx_t)
        out: Dict[str, torch.Tensor] = dict(causal)
        z_t = causal["z_t"]
        if state_next is not None:
            z_next = self.encode(state_next)
            dz_true = z_next - z_t
            inv_parts = [z_t, z_next, dz_true]
            if ctx_t is not None and self.ctx_dim > 0:
                inv_parts.append(ctx_t)
            out["z_next"] = z_next
            out["delta_z_true"] = dz_true
            out["inverse_logits"] = self.inverse_head(torch.cat(inv_parts, dim=-1))
        if action_targets is not None:
            a_emb = self.action_embed(action_targets.clamp(0, self.num_actions - 1))
            fa_in = torch.cat([z_t, a_emb], dim=-1)
            out["pred_delta_z"] = self.forward_head(fa_in)
            out["pred_change_logit"] = self.change_head(fa_in).squeeze(-1)
        return out

    def compute_loss(
        self,
        state_t: torch.Tensor,
        state_next: torch.Tensor,
        action_targets: torch.Tensor,
        changed_targets: torch.Tensor,
        *,
        ctx_t: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
        w_policy: float = 1.0,
        w_inverse: float = 0.0,
        w_forward: float = 0.0,
        w_change: float = 0.0,
    ) -> STPLossOutput:
        out = self.forward(state_t, state_next=state_next, action_targets=action_targets, ctx_t=ctx_t)
        policy_ce = F.cross_entropy(out["policy_logits"], action_targets, weight=class_weights)
        inverse_ce = F.cross_entropy(out["inverse_logits"], action_targets, weight=class_weights)
        # Detach target z_next to prevent representation collapse on forward MSE.
        forward_mse = F.smooth_l1_loss(out["pred_delta_z"], out["delta_z_true"].detach())
        change_bce = F.binary_cross_entropy_with_logits(
            out["pred_change_logit"], changed_targets.float()
        )
        total = (
            float(w_policy) * policy_ce
            + float(w_inverse) * inverse_ce
            + float(w_forward) * forward_mse
            + float(w_change) * change_bce
        )
        return STPLossOutput(
            total_loss=total,
            policy_ce=policy_ce,
            inverse_ce=inverse_ce,
            forward_mse=forward_mse,
            change_bce=change_bce,
        )


__all__ = ["STPLossOutput", "STPTransitionModel"]
