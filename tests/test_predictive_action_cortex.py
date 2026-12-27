"""Unit tests for Counterfactual Predictive Action Cortex (CPAC)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from avcs.models.predictive_action_cortex import (
    CPACSessionTracker,
    LatentOutcomeWorldModel,
    TopologicalPointerConsensus,
)


def test_world_model_zero_init_preserves_identity_and_base_logits():
    torch.manual_seed(7)
    wm = LatentOutcomeWorldModel(state_dim=64, query_dim=48, num_actions=10, latent_dim=32, hidden_dim=64)
    vis = torch.randn(4, 64)
    qry = torch.randn(4, 48)
    base_logits = torch.randn(4, 10)
    xy = torch.rand(4, 2)
    diff = torch.tensor([0.0, 0.0003, 0.0236, 0.095])

    refined, rollout = wm.counterfactual_refine(
        vis, qry, base_logits, target_xy=xy, prev_pixel_diff=diff
    )
    assert torch.allclose(refined, base_logits, atol=1e-6)
    assert torch.allclose(rollout.delta_logits, torch.zeros_like(base_logits), atol=1e-6)
    assert rollout.action_change_probs.shape == (4, 10)
    assert rollout.action_progress.shape == (4, 10)
    assert torch.all(rollout.action_expected_norm == 0.0)


def test_world_model_training_step_learns_change_progress_and_surprise():
    torch.manual_seed(11)
    wm = LatentOutcomeWorldModel(state_dim=32, query_dim=32, num_actions=10, latent_dim=16, hidden_dim=48)
    opt = torch.optim.Adam(wm.parameters(), lr=3e-3)

    # Synthetic causal world: action 5 (scroll) changes screen strongly; action 9 (stop) stays static at progress=1.0
    n = 64
    vis_t = torch.randn(n, 32)
    qry_t = torch.randn(n, 32)
    act = torch.where(torch.arange(n) % 2 == 0, torch.full((n,), 5), torch.full((n,), 9))
    vis_next = vis_t.clone()
    is_scroll = act == 5
    vis_next[is_scroll] = vis_t[is_scroll] + 2.0
    tgt_change = is_scroll.float()
    tgt_prog = torch.where(is_scroll, torch.full((n,), 0.3), torch.full((n,), 1.0))

    init_loss = wm.compute_loss(
        vis_t, qry_t, act,
        next_visual_state=vis_next,
        target_next_change=tgt_change,
        target_progress=tgt_prog,
    )["loss"].item()

    for _ in range(80):
        opt.zero_grad()
        loss_dict = wm.compute_loss(
            vis_t, qry_t, act,
            next_visual_state=vis_next,
            target_next_change=tgt_change,
            target_progress=tgt_prog,
        )
        loss_dict["loss"].backward()
        opt.step()

    final_loss = loss_dict["loss"].item()
    assert final_loss < init_loss * 0.25

    with torch.no_grad():
        pred_scroll = wm(vis_t[:1], qry_t[:1], torch.tensor([5]))
        pred_stop = wm(vis_t[1:2], qry_t[1:2], torch.tensor([9]))
        assert pred_scroll.pred_change_prob.item() > 0.85
        assert pred_stop.pred_change_prob.item() < 0.15
        assert pred_stop.pred_progress.item() > pred_scroll.pred_progress.item() + 0.4

        # Surprise: matching expected next state has low surprise; unexpected jump has high surprise
        ok_rep = wm.compute_surprise(vis_next[:1], pred_scroll.pred_next_z)
        bad_rep = wm.compute_surprise(vis_t[:1] - 5.0, pred_scroll.pred_next_z)
        assert bad_rep.combined_surprise.item() > ok_rep.combined_surprise.item() + 0.2


def test_topological_consensus_handles_large_button_ambiguity_and_degenerate_maps():
    gate = TopologicalPointerConsensus(kernel_size=3, sigma=1.0, suppression_radius=2)
    h, w = 24, 38

    # 1. Large 3x3 button: every patch gets ~1/9 = 0.111 (raw peak_prob would falsely refuse at 0.75!)
    big_btn = torch.zeros(1, h, w)
    big_btn[0, 10:13, 20:23] = 1.0
    big_btn = big_btn / big_btn.sum()
    out_big = gate(big_btn)
    assert float(big_btn.max().item()) < 0.12
    assert out_big.mode_mass.item() > 0.50
    assert out_big.effective_confidence.item() > 0.80
    assert not out_big.is_ambiguous.item()
    assert not out_big.is_degenerate.item()
    assert abs(out_big.consensus_coords[0, 0].item() - (21.5 / w)) < 0.02
    assert abs(out_big.consensus_coords[0, 1].item() - (11.5 / h)) < 0.02

    # 2. Duplicate/ambiguous icons: two equal peaks far apart (e.g. two copy icons)
    dup = torch.zeros(1, h, w)
    dup[0, 5, 5] = 0.5
    dup[0, 5, 30] = 0.5
    out_dup = gate(dup)
    assert out_dup.is_ambiguous.item()
    assert out_dup.ambiguity_margin.item() < 0.05
    # Consensus stays on one mode rather than landing in empty space between them!
    x_dup = out_dup.consensus_coords[0, 0].item()
    assert x_dup < 0.25 or x_dup > 0.70
    assert out_dup.effective_confidence.item() < 0.30

    # 3. Uniform blank screen: must fail closed with 0 confidence
    blank = torch.full((1, h, w), 1.0 / (h * w))
    out_blank = gate(blank)
    assert out_blank.is_degenerate.item()
    assert out_blank.effective_confidence.item() == 0.0

    # 4. NaN / zero map: must fail closed cleanly without crashing
    bad = torch.full((2, h * w), float("nan"))
    bad[1] = 0.0
    out_bad = gate(bad, grid_hw=(h, w))
    assert out_bad.is_degenerate.all()
    assert torch.all(out_bad.effective_confidence == 0.0)
    assert torch.isfinite(out_bad.consensus_coords).all()

    # 5. Differentiability check
    logits = torch.randn(2, h * w, requires_grad=True)
    probs = F.softmax(logits, dim=-1)
    out_diff = gate(probs, grid_hw=(h, w))
    out_diff.effective_confidence.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_cpac_session_tracker_detects_dead_click_and_stagnation_escalation():
    torch.manual_seed(17)
    wm = LatentOutcomeWorldModel(state_dim=16, query_dim=16, num_actions=10, latent_dim=12, hidden_dim=32)
    # Train briefly so action 5 (scroll) predicts high change prob and action 8 (wait) predicts low.
    opt = torch.optim.Adam(wm.parameters(), lr=5e-3)
    vis = torch.randn(32, 16)
    qry = torch.randn(32, 16)
    act = torch.where(torch.arange(32) % 2 == 0, torch.full((32,), 5), torch.full((32,), 8))
    nxt = vis.clone()
    nxt[act == 5] = vis[act == 5] + 1.5
    tgt_c = (act == 5).float()
    for _ in range(70):
        opt.zero_grad()
        wm.compute_loss(vis, qry, act, next_visual_state=nxt, target_next_change=tgt_c)["loss"].backward()
        opt.step()

    tracker = CPACSessionTracker(wm, surprise_threshold=0.45, max_consecutive_surprises=2, max_stagnation_steps=3)

    # First observation has no prior expectation
    v0 = tracker.observe_outcome("sess_a", vis[:1], actual_pixel_diff=0.0)
    assert not v0.has_prior_prediction and v0.recommended_fallback == "continue"

    # Expected mutation succeeds -> low surprise, continue
    tracker.record_expectation("sess_a", vis[:1], qry[:1], action_idx=5)
    v1 = tracker.observe_outcome("sess_a", nxt[:1], actual_pixel_diff=0.04)
    assert v1.has_prior_prediction and v1.actual_changed
    assert not v1.unexpected_outcome and v1.recommended_fallback == "continue"

    # Dead click/scroll: expected mutation, screen frozen -> surprise + verify_or_retry
    tracker.record_expectation("sess_a", vis[:1], qry[:1], action_idx=5)
    v2 = tracker.observe_outcome("sess_a", vis[:1], actual_pixel_diff=0.0)
    assert v2.unexpected_outcome and v2.consecutive_surprises == 1
    assert v2.recommended_fallback == "verify_or_retry"

    # Second consecutive failure -> stop_and_escalate
    tracker.record_expectation("sess_a", vis[:1], qry[:1], action_idx=5)
    v3 = tracker.observe_outcome("sess_a", vis[:1], actual_pixel_diff=float("nan"))
    assert v3.actual_pixel_diff == 0.0
    assert v3.consecutive_surprises == 2 and v3.recommended_fallback == "stop_and_escalate"

    # Clearing session resets cleanly
    tracker.clear_session("sess_a")
    assert not tracker.observe_outcome("sess_a", vis[:1], actual_pixel_diff=0.0).has_prior_prediction


def test_cpac_session_tracker_bounded_eviction():
    wm = LatentOutcomeWorldModel(state_dim=8, query_dim=8, num_actions=10, latent_dim=8, hidden_dim=16)
    tracker = CPACSessionTracker(wm, max_sessions=2)
    z = torch.zeros(1, 8)
    for sid in ("s1", "s2", "s3"):
        tracker.record_expectation(sid, z, z, action_idx=0)
    assert "s1" not in tracker._sessions
    assert set(tracker._sessions.keys()) == {"s2", "s3"}


def test_vla_engine_topological_consensus_opt_in_ambiguity_gate():
    import numpy as np
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    class _BimodalModel:
        def eval(self):
            return self

        def to(self, *_a, **_kw):
            return self

        def forward(self, *_a, **_kw):
            return self.__call__(*_a, **_kw)

        def __call__(self, *_a, **_kw):
            probs = torch.zeros(1, 10, 16)
            probs[0, 2, 2] = 0.52
            probs[0, 2, 13] = 0.48
            flat = probs.view(1, -1)
            # Logits scaled so confidence_temperature=0.05 sees peak >= 0.75, while
            # unsharpened TopologicalPointerConsensus still sees equal competing modes!
            logits = torch.log(flat.clamp_min(1e-9))
            return {
                "action_logits": torch.tensor([[10.0] + [0.0] * 9]),
                "attn_logits": logits,
                "attn_probs": flat,
                "grid_hw": (10, 16),
                "subpixel_coords": torch.tensor([[2.5 / 16.0, 2.5 / 10.0]]),
                "target_coords": torch.tensor([[2.5 / 16.0, 2.5 / 10.0]]),
                "action_names": ["left_click"],
            }

    frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    # Default: disabled (raw confidence_temperature=0.05 lets peak 0.52>0.48 pass!)
    eng_off = FastVLAInferenceEngine(
        model=_BimodalModel(),
        dry_run=True,
        enable_rolling_kv=False,
        confidence_temperature=0.05,
    )
    res_off = eng_off.act(frame, "click copy icon")
    assert res_off["topological_consensus"] is None
    assert res_off["authorized"] is True
    assert res_off["action"] == "left_click"

    # Opt-in ambiguity rejection fails closed to wait on competing distant peaks
    eng_on = FastVLAInferenceEngine(
        model=_BimodalModel(),
        dry_run=True,
        enable_rolling_kv=False,
        confidence_temperature=0.05,
        enable_topological_consensus=True,
        reject_ambiguous_pointer=True,
    )
    res_on = eng_on.act(frame, "click copy icon")
    assert res_on["topological_consensus"]["is_ambiguous"] is True
    assert res_on["authorized"] is False
    assert res_on["action"] == "wait"


