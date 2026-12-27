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
        p = next(self.encoder.parameters())
        return self.encoder(state_t.to(device=p.device, dtype=p.dtype))

    def _encode_no_dropout(self, state_t: torch.Tensor) -> torch.Tensor:
        """Encode without stochastic dropout masks so target deltas are noise-free."""
        dropouts = [m for m in self.encoder.modules() if isinstance(m, nn.Dropout)]
        prev_modes = [m.training for m in dropouts]
        try:
            for m in dropouts:
                m.eval()
            with torch.no_grad():
                return self.encode(state_t)
        finally:
            for m, mode in zip(dropouts, prev_modes):
                m.train(mode)

    def _validate_ctx(self, ctx_t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.ctx_dim > 0:
            if ctx_t is None:
                raise ValueError(f"ctx_t is required when ctx_dim={self.ctx_dim}")
            if ctx_t.ndim != 2 or ctx_t.shape[-1] != self.ctx_dim:
                raise ValueError(f"Expected ctx_t shape (B, {self.ctx_dim}), got {tuple(ctx_t.shape)}")
            p = next(self.policy_head.parameters())
            return ctx_t.to(device=p.device, dtype=p.dtype)
        if ctx_t is not None:
            raise ValueError("ctx_t was provided but STPTransitionModel was constructed with ctx_dim=0")
        return None

    def _validate_actions(self, action_targets: torch.Tensor) -> torch.Tensor:
        act = action_targets.long()
        if act.numel() > 0 and bool(((act < 0) | (act >= self.num_actions)).any().item()):
            raise ValueError(f"action_targets out of range [0, {self.num_actions})")
        return act

    def predict_causal_action(
        self,
        state_t: torch.Tensor,
        ctx_t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Strictly causal inference: never touches ``state_next``."""
        z_t = self.encode(state_t)
        ctx = self._validate_ctx(ctx_t)
        inp = torch.cat([z_t, ctx], dim=-1) if ctx is not None else z_t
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
            ctx = self._validate_ctx(ctx_t)
            if ctx is not None:
                inv_parts.append(ctx)
            out["z_next"] = z_next
            out["delta_z_true"] = dz_true
            out["inverse_logits"] = self.inverse_head(torch.cat(inv_parts, dim=-1))
        if action_targets is not None:
            act_valid = self._validate_actions(action_targets).to(device=z_t.device)
            a_emb = self.action_embed(act_valid).to(dtype=z_t.dtype)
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
        act_valid = self._validate_actions(action_targets)
        out = self.forward(state_t, state_next=state_next, action_targets=act_valid, ctx_t=ctx_t)
        dev = out["policy_logits"].device
        zero = out["z_t"].float().sum() * 0.0
        cw = class_weights.to(device=dev, dtype=torch.float32) if class_weights is not None else None
        act_dev = act_valid.to(device=dev)

        policy_ce = (
            F.cross_entropy(out["policy_logits"].float(), act_dev, weight=cw)
            if float(w_policy) > 0.0
            else zero
        )
        inverse_ce = (
            F.cross_entropy(out["inverse_logits"].float(), act_dev, weight=cw)
            if float(w_inverse) > 0.0
            else zero
        )
        if float(w_forward) > 0.0:
            # No-dropout target encoding prevents independent dropout noise on static frames.
            z_t_tgt = self._encode_no_dropout(state_t).float()
            z_next_tgt = self._encode_no_dropout(state_next).float()
            forward_mse = F.smooth_l1_loss(out["pred_delta_z"].float(), (z_next_tgt - z_t_tgt).detach())
        else:
            forward_mse = zero
        change_bce = (
            F.binary_cross_entropy_with_logits(
                out["pred_change_logit"].float(),
                changed_targets.to(device=dev, dtype=torch.float32),
            )
            if float(w_change) > 0.0
            else zero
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
