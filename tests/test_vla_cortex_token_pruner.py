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
