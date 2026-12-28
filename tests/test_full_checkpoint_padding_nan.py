"""
Regression tests for the NaN guard in ``FullCheckpointer.restore_checkpoint``.

The unsharded restore path NaN-fills every FSDP flat parameter, copies back only the regions
described by ``_shard_param_infos``, and then rejects the load if anything is still NaN. FSDP's
``_get_shard_metadata`` deliberately skips padding entries, so padding slots are never written and
stay NaN on a perfectly good checkpoint. Padding appears both from 16-byte alignment
(``use_orig_params=True``, e.g. a ``(1,)``-shaped parameter) and from world-size divisibility.

These tests pin both halves of the contract: padding must not trip the guard, a real NaN inside a
restored region still must.
"""

import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from olmo.checkpoint import FullCheckpointer
from olmo.config import OptimizerConfig, OptimizerType, TrainConfig
from olmo.optim import build_optimizer


class TinyModelWithScalar(nn.Module):
    """A module whose flat parameter is forced to carry alignment padding.

    ``dummy_state`` (a no-decay parameter name) has numel 1 here, which is not a multiple of the 4 fp32 elements that FSDP aligns to,
    so flattening inserts 3 padding elements after it.
    """

    def __init__(self):
        super().__init__()
        self.dummy_state = nn.Parameter(torch.zeros(1))
        self.lin = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) * self.dummy_state.exp()

    def _make_state_dict_compatible(self, state_dict):
        return state_dict, {key: {key} for key in state_dict}


@pytest.fixture
def process_group():
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12377"
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _build(config: TrainConfig):
    model = FSDP(TinyModelWithScalar(), use_orig_params=True, device_id=torch.device("cpu"))
    optim = build_optimizer(config, model)
    return model, optim


def _flat_params_have_padding(model: FSDP) -> bool:
    for module in model.modules():
        if not isinstance(module, FSDP):
            continue
        for param in module.params:
            if any(param._is_padding_mask):
                return True
    return False


def test_restore_tolerates_alignment_padding(process_group, tmp_path: Path):
    """A checkpoint of a model with a numel-1 parameter must round-trip without raising."""
    config = TrainConfig(
        save_overwrite=True,
        optimizer=OptimizerConfig(name=OptimizerType.adamw, learning_rate=0.1, weight_decay=0.1),
    )
    model, optim = _build(config)
    assert _flat_params_have_padding(model), "test model does not exercise flat-param padding"

    checkpointer = FullCheckpointer(config)
    checkpoint_dir = tmp_path / "checkpoint"
    checkpointer.save_checkpoint(checkpoint_dir, model, optim, {})

    model2, optim2 = _build(config)
    checkpointer.restore_checkpoint(checkpoint_dir, model2, optim2, load_optimizer_state=False)

    with FSDP.summon_full_params(model), FSDP.summon_full_params(model2):
        torch.testing.assert_close(model.lin.weight, model2.lin.weight)
        torch.testing.assert_close(model.lin.bias, model2.lin.bias)
        torch.testing.assert_close(model.dummy_state, model2.dummy_state)

    # The padding slots are left as NaN (nothing writes them), but they are never part of any
    # parameter view, so training on the restored model stays finite.
    model2(torch.rand(4, 4)).sum().backward()
    optim2.step()
    for name, param in model2.named_parameters():
        assert torch.isfinite(param).all(), f"{name} went non-finite after a step"


def test_restore_still_rejects_nan_in_restored_region(process_group, tmp_path: Path):
    """A genuine NaN inside a region the restore actually copies must still be rejected."""
    config = TrainConfig(
        save_overwrite=True,
        optimizer=OptimizerConfig(name=OptimizerType.adamw, learning_rate=0.1, weight_decay=0.1),
    )
    model, optim = _build(config)

    checkpointer = FullCheckpointer(config)
    checkpoint_dir = tmp_path / "checkpoint"
    checkpointer.save_checkpoint(checkpoint_dir, model, optim, {})

    # Corrupt the saved weights with a real NaN.
    model_path = checkpoint_dir / "model.pt"
    state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict["lin.weight"][0, 0] = torch.nan
    torch.save(state_dict, model_path)

    model2, optim2 = _build(config)
    with pytest.raises(ValueError, match="contains NaNs"):
        checkpointer.restore_checkpoint(checkpoint_dir, model2, optim2, load_optimizer_state=False)
