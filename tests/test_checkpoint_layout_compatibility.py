"""Checkpoint migration across the two supported Qwen decoder layouts."""
import pytest
import torch
from torch import nn

from kaggle.train_vla_gui_actor import load_checkpoint_into_model


def tiny_model(nested):
    model = nn.Module()
    model.backbone = nn.Module()
    model.backbone.model = nn.Module()
    decoder = model.backbone.model
    if nested:
        decoder.language_model = nn.Module()
        decoder = decoder.language_model
    decoder.layers = nn.ModuleList([nn.Linear(2, 2, bias=False)])
    model.head = nn.Linear(2, 1, bias=False)
    return model


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("ddp", [False, True])
def test_decoder_layout_restores_exact_weights(tmp_path, nested, ddp):
    source, target = tiny_model(not nested), tiny_model(nested)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(0.375)
    path = tmp_path / "adapter.pt"
    torch.save({"model_state_dict": {
        ("module." if ddp else "") + key: value
        for key, value in source.state_dict().items()
    }}, path)
    result = load_checkpoint_into_model(target, path)
    assert result["head_missing"] == result["unexpected"] == []
    for parameter in target.parameters():
        assert torch.equal(parameter, torch.full_like(parameter, 0.375))


@pytest.mark.parametrize("fault", ["collision", "shape", "unknown", "missing"])
def test_invalid_checkpoint_does_not_modify_existing_weights(tmp_path, fault):
    target = tiny_model(False)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    state = {key: torch.ones_like(value) for key, value in before.items()}
    key = "backbone.model.layers.0.weight"
    if fault == "collision":
        state["module." + key] = torch.zeros_like(state[key])
    elif fault == "shape":
        state[key] = torch.zeros(3, 2)
    elif fault == "unknown":
        state["backbone.model.other.layers.0.weight"] = torch.zeros(2, 2)
    else:
        del state[key]
    path = tmp_path / "invalid.pt"
    torch.save({"model_state_dict": state}, path)
    with pytest.raises(ValueError):
        load_checkpoint_into_model(target, path)
    for key, value in target.state_dict().items():
        assert torch.equal(value, before[key]), key
