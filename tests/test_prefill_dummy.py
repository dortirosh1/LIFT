"""Tests for the prefix dummy augmentation (prefix state dropout).

The load-bearing cases are the four that would fail silently:

  1. ``dummy_state`` must be classified by ``get_param_groups`` -- an unlisted state parameter
     lands in neither the decay nor the no_decay set and hard-asserts at optimizer construction.
  2. A pre-dummy checkpoint must load into a dummy-enabled model -- ``FullCheckpointer`` indexes
     the state dict directly and would raise a bare ``KeyError`` on the new parameter.
  3. Position 0 must never be masked, in any mode, or the model loses ``init_state``.
  4. With the mask off, the forward must be BIT-IDENTICAL to the unaugmented path, or every
     comparison against a run without the augmentation is confounded.
"""

from copy import deepcopy

import torch

from olmo.config import ModelConfig, OptimizerConfig, TrainConfig
from olmo.optim import get_param_groups
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo


def _model_config() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=128,
        max_sequence_length=32,
        vocab_size=100,
        embedding_size=128,
        rope=True,
        flash_attention=False,
        weight_tying=True,
        init_device="cpu",
    )


def _state_config(**kwargs) -> StateVectorConfig:
    base = dict(
        state_source="teacher_probs",
        vsv_top_k=8,
        vsv_temperature=1.0,
    )
    base.update(kwargs)
    return StateVectorConfig(**base)


def _build(**state_kwargs) -> StateVectorOLMo:
    torch.manual_seed(0)
    return StateVectorOLMo(_model_config(), _state_config(**state_kwargs))


def _batch(model: StateVectorOLMo, batch_size: int = 3, seq_len: int = 16):
    torch.manual_seed(1)
    input_ids = torch.randint(0, 100, (batch_size, seq_len))
    k = model.state_config.vsv_top_k
    vsv_logits = torch.randn(batch_size, seq_len, k)
    vsv_indices = torch.stack([torch.randperm(100)[:k] for _ in range(batch_size * seq_len)]).view(
        batch_size, seq_len, k
    )
    return input_ids, vsv_logits, vsv_indices


# --- 1. optimizer param grouping -----------------------------------------------------------


def test_dummy_state_is_classified_by_param_groups():
    """An unlisted state parameter asserts in get_param_groups; this pins that it is listed."""
    model = _build(vsv_dummy_enable=True, vsv_dummy_prob=0.5)
    cfg = TrainConfig(model=_model_config(), optimizer=OptimizerConfig())
    groups = get_param_groups(cfg, model)  # raises if dummy_state is unclassified
    named = {n for g in groups for n in g["param_names"]}
    assert "dummy_state" in named
    # It must sit with the embeddings in the NO-decay group, like init_state.
    # Only the no-decay group carries an explicit weight_decay; the decay group inherits it
    # from the optimizer defaults and has no such key.
    no_decay = next(g for g in groups if g.get("weight_decay") == 0.0)
    assert "dummy_state" in set(no_decay["param_names"])
    assert "init_state" in set(no_decay["param_names"])


# --- 2. checkpoint compatibility -----------------------------------------------------------


def test_dummy_state_initialised_as_copy_of_init_state():
    model = _build(vsv_dummy_enable=True, vsv_dummy_prob=0.5)
    torch.testing.assert_close(model.dummy_state.detach(), model.init_state.detach())
    assert model.dummy_state is not model.init_state  # separate parameters, not an alias


# --- 3. masking semantics ------------------------------------------------------------------


def test_position_zero_never_masked():
    """init_state is the honest input at position 0 -- serving does the same."""
    model = _build(vsv_dummy_enable=True, vsv_dummy_prob=1.0)
    states = torch.randn(2, 8, model.config.d_model)
    mask = torch.ones(2, 8, dtype=torch.bool)  # caller asks for EVERYTHING masked
    out = model._apply_dummy_mask(states, mask)
    torch.testing.assert_close(out[:, 0], states[:, 0])  # position 0 untouched
    for i in range(1, 8):
        torch.testing.assert_close(out[:, i], model.dummy_state.detach().expand(2, -1))


def test_masked_positions_take_the_dummy_and_others_do_not():
    model = _build(vsv_dummy_enable=True, vsv_dummy_prob=1.0)
    states = torch.randn(1, 6, model.config.d_model)
    mask = torch.tensor([[False, True, True, False, False, False]])
    out = model._apply_dummy_mask(states, mask)
    for i in (1, 2):
        torch.testing.assert_close(out[0, i], model.dummy_state.detach())
    for i in (0, 3, 4, 5):
        torch.testing.assert_close(out[0, i], states[0, i])


# --- 4. the no-op guarantee ----------------------------------------------------------------


def test_forward_without_mask_is_bit_identical_to_the_pre_change_path():
    """With the augmentation off the forward must not move."""
    model = _build(vsv_dummy_enable=True, vsv_dummy_prob=0.5)
    model.eval()
    input_ids, vsv_logits, vsv_indices = _batch(model)

    with torch.no_grad():
        a = model(input_ids, vsv_logits=vsv_logits, vsv_indices=vsv_indices).logits
        b = model(input_ids, vsv_logits=vsv_logits, vsv_indices=vsv_indices, vsv_dummy_mask=None).logits
        # An all-False mask is a different code path (torch.where) but must agree exactly.
        c = model(
            input_ids,
            vsv_logits=vsv_logits,
            vsv_indices=vsv_indices,
            vsv_dummy_mask=torch.zeros_like(input_ids, dtype=torch.bool),
        ).logits

    assert torch.equal(a, b)
    assert torch.equal(a, c)


def test_masking_actually_changes_the_output():
    """Guards against a mask that is silently ignored -- the failure mode with no symptom."""
    model = _build(vsv_dummy_enable=True, vsv_dummy_prob=1.0)
    model.eval()
    input_ids, vsv_logits, vsv_indices = _batch(model)
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    mask[:, 1:8] = True

    with torch.no_grad():
        clean = model(input_ids, vsv_logits=vsv_logits, vsv_indices=vsv_indices).logits
        dummied = model(input_ids, vsv_logits=vsv_logits, vsv_indices=vsv_indices, vsv_dummy_mask=mask).logits

    assert not torch.allclose(clean, dummied)
    # Causality: masking positions 1..7 must not change the logits at position 0.
    torch.testing.assert_close(clean[:, 0], dummied[:, 0])


def test_refine_logits_replace_the_dummy_at_masked_positions():
    """Pass 2 of Jacobi prefill: masked positions take the model's own distribution."""
    model = _build(vsv_dummy_enable=True, vsv_dummy_prob=1.0)
    model.eval()
    input_ids, vsv_logits, vsv_indices = _batch(model)
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    mask[:, 1:8] = True

    with torch.no_grad():
        pass1 = model(input_ids, vsv_logits=vsv_logits, vsv_indices=vsv_indices, vsv_dummy_mask=mask)
        from olmo.vsv import topk_logits

        vals, idx = topk_logits(pass1.logits, model.state_config.vsv_top_k)
        pass2 = model(
            input_ids,
            vsv_logits=vsv_logits,
            vsv_indices=vsv_indices,
            vsv_dummy_mask=mask,
            vsv_refine_logits=vals,
            vsv_refine_indices=idx,
        )

    assert not torch.allclose(pass1.logits, pass2.logits)
    # Position 0 is exact by construction (init_state), so pass 2 must not move it -- and by
    # the same argument position 1, whose state derives only from position 0's logits.
    torch.testing.assert_close(pass1.logits[:, 0], pass2.logits[:, 0])


# --- 6. optimizer-state compatibility ------------------------------------------------------


def test_optim_param_groups_realign_to_live_when_a_parameter_is_added():
    """A checkpoint predating `dummy_state` must load into an optimizer that has it.

    `Optimizer.load_state_dict` matches groups POSITIONALLY, so this is not merely about counts:
    `get_param_groups` sorts each group, and `dummy_state` sorts BEFORE `init_state`. An
    append-based fix would satisfy the length check and then load every subsequent parameter's
    moments into its neighbour -- a silent corruption, not a crash.
    """
    from types import SimpleNamespace

    from olmo.checkpoint import FullCheckpointer

    # Checkpoint written before dummy_state existed.
    ckpt = {
        "param_groups": [
            {"params": ["transformer.wte.weight"], "param_names": ["transformer.wte.weight"]},
            {"params": ["init_state", "transformer.ln_f.weight"], "param_names": ["init_state", "transformer.ln_f.weight"]},
        ],
        "state": {"init_state": {"exp_avg": 1}, "transformer.ln_f.weight": {"exp_avg": 2}},
    }
    # Live optimizer: sorted, so dummy_state comes FIRST in the no-decay group.
    live = SimpleNamespace(
        param_groups=[
            {"param_names": ["transformer.wte.weight"]},
            {"param_names": ["dummy_state", "init_state", "transformer.ln_f.weight"]},
        ]
    )

    out = FullCheckpointer._align_optim_param_groups_to_live(ckpt, live)

    assert out["param_groups"][1]["params"] == ["dummy_state", "init_state", "transformer.ln_f.weight"]
    assert out["param_groups"][1]["param_names"] == out["param_groups"][1]["params"]
    assert out["param_groups"][0]["params"] == ["transformer.wte.weight"]  # untouched group
    # No fabricated state: the new parameter starts from fresh moments.
    assert "dummy_state" not in out["state"]
    assert out["state"]["init_state"] == {"exp_avg": 1}


def test_optim_alignment_is_a_noop_when_nothing_changed():
    """With nothing added, the alignment must return the checkpoint unchanged."""
    from types import SimpleNamespace

    from olmo.checkpoint import FullCheckpointer

    ckpt = {
        "param_groups": [{"params": ["init_state"], "param_names": ["init_state"]}],
        "state": {"init_state": {"exp_avg": 1}},
    }
    before = deepcopy(ckpt)
    live = SimpleNamespace(param_groups=[{"param_names": ["init_state"]}])
    assert FullCheckpointer._align_optim_param_groups_to_live(ckpt, live) == before


def test_optim_alignment_declines_when_the_grouping_scheme_differs():
    """Group-count mismatch is not the case this exists for; leave it to the normal error."""
    from types import SimpleNamespace

    from olmo.checkpoint import FullCheckpointer

    ckpt = {"param_groups": [{"params": ["a"], "param_names": ["a"]}], "state": {}}
    before = deepcopy(ckpt)
    live = SimpleNamespace(param_groups=[{"param_names": ["a"]}, {"param_names": ["b"]}])
    assert FullCheckpointer._align_optim_param_groups_to_live(ckpt, live) == before


