from __future__ import annotations

import torch

from avcs.models.vla_cortex import ShowUITokenPruner


def _inputs(batch: int = 2, count: int = 12, dim: int = 8):
    features = torch.arange(batch * count * dim, dtype=torch.float32).reshape(batch, count, dim)
    # Mimic multi-axis rotary position IDs: (axes, batch, sequence).
    positions = torch.stack(
        [
            torch.arange(count).expand(batch, -1),
            (torch.arange(count) * 3 + 7).expand(batch, -1),
            (torch.arange(count) * 5 + 11).expand(batch, -1),
        ]
    )
    return features, positions


def test_untrained_pruner_is_disabled_and_returns_sequence_unchanged(monkeypatch):
    pruner = ShowUITokenPruner(in_dim=8, target_budget=4, min_budget=2)
    pruner.eval()
    features, position_ids = _inputs()
    monkeypatch.setattr(
        pruner.score_net,
        "forward",
        lambda *_: (_ for _ in ()).throw(AssertionError("untrained score_net must not run")),
    )

    result = pruner(features, grid_hw=(3, 4), position_ids=position_ids)

    assert result.tokens.shape == features.shape
    assert torch.equal(result.tokens, features)
    assert torch.equal(result.indices, torch.arange(12).expand(2, -1))
    assert torch.equal(result.position_ids, position_ids)
    assert result.keep_mask.all()
    assert result.raw_scores is None


def test_enable_flag_alone_does_not_activate_untrained_pruning():
    pruner = ShowUITokenPruner(in_dim=8, target_budget=4, min_budget=2, enabled=True)
    pruner.eval()
    features, _ = _inputs()

    result = pruner(features, grid_hw=(3, 4))

    assert result.tokens.shape[1] == 12
    assert result.keep_mask.all()


def test_trained_enabled_pruner_keeps_original_multiaxis_position_ids():
    pruner = ShowUITokenPruner(
        in_dim=8,
        target_budget=4,
        min_budget=2,
        enabled=True,
        trained=True,
    )
    pruner.eval()
    features, position_ids = _inputs()

    result = pruner(features, grid_hw=(3, 4), position_ids=position_ids)

    assert result.tokens.shape == (2, 4, 8)
    assert result.position_ids.shape == (3, 2, 4)
    expected = torch.gather(
        position_ids,
        -1,
        result.indices.unsqueeze(0).expand(3, -1, -1),
    )
    assert torch.equal(result.position_ids, expected)
    assert torch.equal(result.indices, result.indices.sort(dim=1).values)
    assert torch.equal(result.tokens, torch.gather(features, 1, result.indices.unsqueeze(-1).expand(-1, -1, 8)))


def test_training_pruning_requires_explicit_training_opt_in():
    features, _ = _inputs()
    default_pruner = ShowUITokenPruner(in_dim=8, target_budget=4, min_budget=2)
    default_pruner.train()
    assert default_pruner(features, grid_hw=(3, 4)).tokens.shape[1] == 12

    opted_in = ShowUITokenPruner(in_dim=8, target_budget=4, min_budget=2, train_enabled=True)
    opted_in.train()
    assert opted_in(features, grid_hw=(3, 4)).tokens.shape[1] == 4


def test_inter_frame_diff_bonus_preserves_changed_ui_tokens():
    pruner = ShowUITokenPruner(
        in_dim=8,
        target_budget=2,
        min_budget=2,
        edge_weight=0.0,
        variance_weight=0.0,
        enabled=True,
        trained=True,
        inter_frame_diff_weight=5.0,
    ).eval()
    for p in pruner.score_net.parameters():
        torch.nn.init.zeros_(p)

    prev = torch.zeros(1, 16, 8)
    curr = torch.zeros(1, 16, 8)
    curr[0, 13] = 4.0  # Changed popup/button token
    out = pruner(curr, grid_hw=(4, 4), prev_features=prev)
    assert out.tokens.shape == (1, 2, 8)
    assert 13 in out.indices[0].tolist()
    assert torch.isfinite(out.tokens).all()


def test_window_selection_preserves_contiguous_neighborhood():
    pruner = ShowUITokenPruner(
        in_dim=8,
        target_budget=4,
        min_budget=4,
        edge_weight=0.0,
        variance_weight=0.0,
        enabled=True,
        trained=True,
        window_size=2,
    ).eval()
    with torch.no_grad():
        for p in pruner.score_net.parameters():
            p.zero_()
        # Make score_net output equal to token[..., 0] cleanly via first layer/bias or direct hook
    pruner.score_net = torch.nn.Sequential(
        torch.nn.Linear(8, 1, bias=False),
    )
    with torch.no_grad():
        pruner.score_net[0].weight.zero_()
        pruner.score_net[0].weight[0, 0] = 1.0

    feats = torch.zeros(1, 16, 8)
    feats[0, 15, 0] = 10.0  # One bright pixel inside bottom-right 2x2 window {10, 11, 14, 15}
    out = pruner(feats, grid_hw=(4, 4))
    assert out.indices[0].tolist() == [10, 11, 14, 15]


def test_neighbor_compensation_blends_dropped_tokens_and_supports_grads():
    pruner = ShowUITokenPruner(
        in_dim=8,
        target_budget=2,
        min_budget=2,
        edge_weight=0.0,
        variance_weight=0.0,
        enabled=True,
        trained=True,
        train_enabled=True,
        neighbor_compensation=True,
        compensation_weight=0.5,
    ).train()
    pruner.score_net = torch.nn.Linear(8, 1, bias=False)
    with torch.no_grad():
        pruner.score_net.weight.zero_()
        pruner.score_net.weight[0, 0] = 1.0

    base = torch.tensor([[
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # kept (idx 0)
        [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # dropped -> nearest idx 0
        [0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # dropped -> nearest idx 3
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # kept (idx 3)
    ]])
    x = base.clone().requires_grad_(True)
    out = pruner(x, grid_hw=(1, 4))
    assert out.indices[0].tolist() == [0, 3]
    # idx 0 absorbed idx 1 ([0, 2, ...]) with alpha=0.5 -> [5, 1, ...]
    torch.testing.assert_close(out.tokens[0, 0, :2], torch.tensor([5.0, 1.0]))
    # idx 3 absorbed idx 2 ([0, 4, ...]) with alpha=0.5 -> [5, 2, ...]
    torch.testing.assert_close(out.tokens[0, 1, :2], torch.tensor([5.0, 2.0]))
    out.tokens.sum().backward()
    assert x.grad is not None and x.grad[0, 1, 1].item() > 0.0
    assert x.grad[0, 2, 1].item() > 0.0
