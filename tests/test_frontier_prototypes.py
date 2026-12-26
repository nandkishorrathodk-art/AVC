"""Unit tests for opt-in 2025-2026 frontier research prototypes:
- GUIKVCompressor (avcs/models/gui_kv.py)
- EventMemoryForest (avcs/models/event_memory.py)
- STPTransitionModel (avcs/models/stp_gui.py)
"""
from __future__ import annotations

from types import SimpleNamespace
import pytest
import torch

from avcs.models.event_memory import EventMemoryForest
from avcs.models.gui_kv import GUIKVCompressor
from avcs.models.stp_gui import STPTransitionModel


def test_gui_kv_supports_v4_v5_caches_preserves_prompt_and_does_not_mutate() -> None:
    torch.manual_seed(0)
    seq_len = 10 + 3 * 40
    ranges = [(10, 50), (50, 90), (90, 130)]
    k0 = torch.randn(1, 2, seq_len, 16)
    v0 = torch.randn(1, 2, seq_len, 16)
    k0_orig = k0.clone()

    v5_cache = SimpleNamespace(layers=[SimpleNamespace(keys=k0, values=v0)])
    comp = GUIKVCompressor(keep_ratio=0.35, latest_frame_keep_ratio=0.80, min_visual_per_frame=8)
    out_v5, stats_v5 = comp.compress(v5_cache, ranges)
    assert torch.equal(k0, k0_orig)  # non-mutating
    assert stats_v5.protected_tokens == 10
    assert out_v5[0][0].shape[2] < seq_len
    # First 10 prompt/sink tokens are preserved verbatim.
    assert torch.equal(out_v5[0][0][:, :, :10, :], k0[:, :, :10, :])

    # v4 DynamicCache compatibility (.key_cache/.value_cache)
    v4_cache = SimpleNamespace(key_cache=[k0], value_cache=[v0])
    out_v4, stats_v4 = comp.compress(v4_cache, ranges)
    assert stats_v4.seq_len_after == stats_v5.seq_len_after
    assert torch.equal(out_v4[0][0], out_v5[0][0])

    # Overlapping ranges fail closed.
    with pytest.raises(ValueError, match="overlapping"):
        comp.compress(v5_cache, [(10, 60), (50, 90)])


def test_gui_kv_prunes_temporally_redundant_past_tokens() -> None:
    # Build identical past/current frame tokens except 5 changed tokens in past frame.
    seq_len = 4 + 20 + 20
    ranges = [(4, 24), (24, 44)]
    cur = torch.randn(1, 2, 20, 8)
    past = cur.clone()
    past[:, :, :5, :] = -cur[:, :, :5, :] * 3.0  # strongly changed vs current frame
    k = torch.cat([torch.randn(1, 2, 4, 8), past, cur], dim=2)
    comp = GUIKVCompressor(keep_ratio=0.25, spatial_weight=0.0, temporal_weight=1.0, min_visual_per_frame=5)
    idx = comp.select_indices_for_layer(k, ranges).tolist()
    # All 5 strongly novel past tokens (indices 4..8) must be retained over identical ones.
    for changed_i in range(4, 9):
        assert changed_i in idx


def test_event_memory_forest_collapses_idle_and_retains_old_event() -> None:
    mem = EventMemoryForest(window_size=8, max_events=16, merge_threshold=0.90, time_penalty=0.0)
    distinct_a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    idle_b = torch.tensor([0.0, 1.0, 0.0, 0.0])

    # Important event at step 1, followed by 120 identical idle desktop frames.
    mem.push(distinct_a, action_idx=0, frame_diff=0.42)
    for _ in range(120):
        mem.push(idle_b, action_idx=8, frame_diff=0.0)

    st = mem.stats()
    assert st["fstw_len"] == 8
    assert st["pemf_nodes"] <= 4  # 120 idle frames collapsed tightly!

    hits = mem.retrieve(distinct_a, top_k=2)
    assert hits and hits[0]["first_step"] == 1 and hits[0]["score"] > 0.99

    with pytest.raises(ValueError, match="non-finite"):
        mem.push(torch.tensor([float("nan"), 0.0, 0.0, 0.0]))


def test_stp_transition_model_causal_separation_and_training() -> None:
    torch.manual_seed(3)
    n, d = 64, 16
    s_t = torch.randn(n, d)
    # Action encoded strictly in transition delta (s_next - s_t).
    y = torch.randint(0, 4, (n,))
    s_n = s_t.clone()
    for c in range(4):
        s_n[y == c, c] += 3.0
    chg = torch.ones(n)

    model = STPTransitionModel(state_dim=d, ctx_dim=2, num_actions=4, latent_dim=32, hidden_dim=64)
    ctx = torch.zeros(n, 2)
    # Verify causal prediction does NOT depend on state_next.
    model.eval()
    with torch.no_grad():
        c1 = model.predict_causal_action(s_t, ctx_t=ctx)["policy_logits"]
        c2 = model.forward(s_t, state_next=s_n * 999.0, ctx_t=ctx)["policy_logits"]
    assert torch.allclose(c1, c2, atol=1e-6)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    initial_inv = None
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        lo = model.compute_loss(s_t, s_n, y, chg, ctx_t=ctx, w_policy=1.0, w_inverse=1.0, w_forward=1.0, w_change=1.0)
        if initial_inv is None:
            initial_inv = float(lo.inverse_ce.item())
        lo.total_loss.backward()
        opt.step()
    assert float(lo.inverse_ce.item()) < initial_inv * 0.25


def test_temporal_residual_decay_and_se_gui_dense_reward() -> None:
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import RollingMemoryState, VerifiableGUIRewardLoss

    torch.manual_seed(11)
    vla_flat = MSGUIActorSinglePassVLA(
        dry_run=True, query_dim=32, backbone_hidden_dim=64,
        enable_rolling_kv=True, temporal_residual_decay=1.0,
    )
    with torch.no_grad():
        vla_flat.temporal_residual_head[-1].weight.normal_(std=0.2)
    vla_decay = MSGUIActorSinglePassVLA(
        dry_run=True, query_dim=32, backbone_hidden_dim=64,
        enable_rolling_kv=True, temporal_residual_decay=0.5,
    )
    vla_decay.load_state_dict(vla_flat.state_dict())
    mem = RollingMemoryState()
    mem.step_summaries = [torch.zeros(1, 32), torch.zeros(1, 32), torch.zeros(1, 32), torch.ones(1, 32) * 2.0]
    d_flat = vla_flat._compute_temporal_pointer_residual(mem, 1, torch.device("cpu"))
    d_decay = vla_decay._compute_temporal_pointer_residual(mem, 1, torch.device("cpu"))
    assert d_flat is not None and d_decay is not None
    assert not torch.allclose(d_flat, d_decay)

    # Single-step history must stay identical regardless of decay.
    mem_one = RollingMemoryState()
    mem_one.step_summaries = [torch.ones(1, 32)]
    assert torch.allclose(
        vla_flat._compute_temporal_pointer_residual(mem_one, 1, torch.device("cpu")),
        vla_decay._compute_temporal_pointer_residual(mem_one, 1, torch.device("cpu")),
    )

    # SE-GUI dense exponential point reward must sharpen the near-target gradient vs linear (1 - d).
    r_lin = VerifiableGUIRewardLoss(distance_sigma=0.0)
    r_exp = VerifiableGUIRewardLoss(distance_sigma=0.05)
    t_act = torch.tensor([0, 0])
    t_xy = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    p_xy = torch.tensor([[0.505, 0.5], [0.535, 0.5]])  # 0.005 vs 0.035 norm dist
    _, d_lin = r_lin._compute_spatial_reward(p_xy, t_act, t_xy, None, None)
    _, d_exp = r_exp._compute_spatial_reward(p_xy, t_act, t_xy, None, None)
    assert float(d_exp[0] - d_exp[1]) > 5.0 * float(d_lin[0] - d_lin[1])


def test_engine_event_memory_forest_and_step4_stp_se_flags() -> None:
    import numpy as np
    from avcs.runtime.vla_engine import FastVLAInferenceEngine
    from kaggle.run_step4_windows_stage2 import build_step4_training_options

    class _CtxModel(torch.nn.Module):
        def forward(self, images, **kwargs):
            b = images.shape[0]
            logits = torch.full((b, 10), -5.0)
            logits[:, 8] = 5.0  # wait
            return {
                "action_logits": logits,
                "target_coords": torch.tensor([[0.5, 0.5]] * b),
                "context": torch.ones(b, 16),
            }

    eng = FastVLAInferenceEngine(
        model=_CtxModel(), precision="fp32", enable_event_memory=True, event_memory_max_events=8, max_history_steps=2,
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    for step in range(5):
        out = eng.act(frame, instruction="watch", session_id="s1")
        assert out["event_memory"]["total_steps_seen"] == step + 1
    assert out["event_memory"]["fstw_len"] == 2
    assert out["event_memory"]["pemf_nodes"] >= 1
    eng.clear_session("s1")
    assert "s1" not in eng._session_event_memories

    cfg, opts = build_step4_training_options({
        "AVCS_STEP4_ENABLE_STP_AUX": "1",
        "AVCS_STEP4_WEIGHT_STP_AUX": "0.3",
        "AVCS_STEP4_WEIGHT_VERIFIABLE_REWARD": "0.1",
        "AVCS_STEP4_REWARD_DISTANCE_SIGMA": "0.04",
    })
    assert cfg["enable_stp_aux"] is True and cfg["weight_stp_aux"] == 0.3
    assert cfg["weight_verifiable_reward"] == 0.1 and cfg["reward_distance_sigma"] == 0.04
    assert "--enable-stp-aux" in opts and "--weight-verifiable-reward" in opts


def test_run_ddp_training_stp_aux_scheduler_and_norm_end_to_end(tmp_path) -> None:
    """Regression test for LambdaLR strict=True crash when STP aux adds a param group."""
    import sys
    from pathlib import Path
    kdir = str(Path(__file__).resolve().parents[1] / "kaggle")
    if kdir not in sys.path:
        sys.path.insert(0, kdir)
    import train_vla_gui_actor as trainer

    save_dir = tmp_path / "stp_norm_e2e"
    trainer.run_ddp_training(
        epochs=1,
        batch_size=1,
        micro_batch_size=1,
        grad_accum_steps=2,
        dataset_source="synthetic",
        max_samples=4,
        save_dir=str(save_dir),
        dry_run=True,
        use_rolling_kv=True,
        normalize_masked_loss=True,
        enable_stp_aux=True,
        weight_stp_aux=0.25,
        weight_verifiable_reward=0.05,
        reward_distance_sigma=0.05,
        model_backend="gui_actor_3b",
    )
    ckpts = list(save_dir.glob("*.pt"))
    assert ckpts, "expected saved checkpoint"
    payload = torch.load(ckpts[0], weights_only=False)
    assert payload["stp_aux_enabled"] is True
    assert payload["stp_aux_state_dict"] is not None
    assert payload["normalize_masked_loss"] is True
