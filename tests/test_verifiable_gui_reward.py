"""Unit tests for rule-based VerifiableGUIRewardLoss (UI-R1 / DigiRL / GRPO style)."""
from __future__ import annotations

import torch

from avcs.models.vla_cortex import VerifiableGUIRewardLoss


def test_verifiable_reward_exact_bbox_and_action_hit() -> None:
    torch.manual_seed(0)
    criterion = VerifiableGUIRewardLoss(group_size=8, kl_beta=0.05)

    logits = torch.full((2, 10), -1.0, requires_grad=True)
    ref_logits = torch.zeros((2, 10))
    targets = torch.tensor([1, 6], dtype=torch.long)  # right_click (spatial), hotkey (non-spatial)
    pred_coords = torch.tensor([[0.50, 0.50], [0.00, 0.00]])
    target_coords = torch.tensor([[0.50, 0.50], [0.90, 0.90]])
    target_bboxes = torch.tensor([[0.45, 0.45, 0.55, 0.55], [0.85, 0.85, 0.95, 0.95]])

    out = criterion(
        logits,
        targets,
        pred_coords=pred_coords,
        target_coords=target_coords,
        target_bboxes=target_bboxes,
        ref_action_logits=ref_logits,
    )
    assert torch.isfinite(out["loss"]).item()
    assert out["loss_kl"].item() >= 0.0
    # Row 0 hits bbox (1.0), row 1 is non-spatial (0.0) -> mean 0.5
    assert abs(out["bbox_hit_rate"].item() - 0.5) < 1e-6
    out["loss"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().max().item() < 2.5


def test_verifiable_reward_improves_rare_action_probability_and_respects_kl() -> None:
    torch.manual_seed(42)
    # Start slightly biased away from rare class 1 (right_click)
    logits = torch.tensor([[1.5, -0.5, 0.0, 0.0, 0.0]], requires_grad=True)
    ref_logits = logits.detach().clone()
    targets = torch.tensor([1], dtype=torch.long)
    criterion = VerifiableGUIRewardLoss(
        group_size=16,
        action_reward_weight=1.0,
        spatial_reward_weight=0.5,
        kl_beta=0.02,
        class_reward_scales=[1.0, 2.0, 1.0, 1.0, 1.0],
    )
    opt = torch.optim.SGD([logits], lr=0.4)

    p0 = torch.softmax(logits.detach(), dim=-1)[0, 1].item()
    for _ in range(30):
        opt.zero_grad()
        res = criterion(
            logits,
            targets,
            pred_coords=torch.tensor([[0.5, 0.5]]),
            target_coords=torch.tensor([[0.5, 0.5]]),
            target_bboxes=torch.tensor([[0.45, 0.45, 0.55, 0.55]]),
            ref_action_logits=ref_logits,
        )
        res["loss"].backward()
        opt.step()
    p1 = torch.softmax(logits.detach(), dim=-1)[0, 1].item()
    assert p1 > p0 + 0.15


def test_verifiable_reward_group_size_one_and_mask() -> None:
    torch.manual_seed(7)
    logits = torch.randn(3, 10, requires_grad=True)
    targets = torch.tensor([0, 4, 9], dtype=torch.long)
    mask = torch.tensor([1.0, 0.0, 1.0])
    criterion = VerifiableGUIRewardLoss(group_size=1, kl_beta=0.0)
    out = criterion(logits, targets, action_loss_mask=mask)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]).item()
    assert logits.grad is not None
    assert logits.grad[1].abs().sum().item() == 0.0
