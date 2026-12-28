"""
Tests for the SwiGLU state-vector fusion option.
"""

import torch

from tests._paths import load_train_lift

from olmo.config import ModelConfig
from olmo.state_vector_model import (
    StateFusionLayer,
    StateVectorConfig,
    StateVectorOLMo,
)


def _make_config(d_model: int = 64, n_layers: int = 4) -> ModelConfig:
    return ModelConfig(
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        mlp_hidden_size=d_model * 2,
        vocab_size=128,
        max_sequence_length=32,
        eos_token_id=0,
        rope=True,
        weight_tying=True,
        init_device="cpu",
    )


# --- config schema + validation ----------------------------------


def test_config_defaults():
    cfg = StateVectorConfig()
    assert cfg.swiglu_fusion is False
    print("[OK] StateVectorConfig defaults: swiglu_fusion=False")


# --- wandb config dict ---


def test_get_state_config_dict_includes_new_fields():
    module = load_train_lift()
    sv = StateVectorConfig(swiglu_fusion=True)
    d = module._get_state_config_dict(sv)
    assert d["swiglu_fusion"] is True, f"missing/wrong swiglu_fusion: {d.get('swiglu_fusion')}"
    print("[OK] _get_state_config_dict includes swiglu_fusion")


# --- SwiGLUStateFusion module ---


def _import_swiglu_fusion():
    from olmo.state_vector_model import SwiGLUStateFusion

    return SwiGLUStateFusion


def test_swiglu_fusion_forward_shape():
    SwiGLUStateFusion = _import_swiglu_fusion()
    cfg = _make_config(d_model=64)
    fusion = SwiGLUStateFusion(cfg)
    e = torch.randn(2, 5, cfg.d_model)
    sv = torch.randn(2, 5, cfg.d_model)
    out = fusion(e, sv)
    assert out.shape == e.shape, f"expected {e.shape}, got {out.shape}"
    print(f"[OK] SwiGLUStateFusion output shape == input shape: {out.shape}")


def test_swiglu_fusion_residual_structure():
    """With down_proj.weight zeroed, the SwiGLU branch contributes 0, so fusion(e, sv) == e."""
    SwiGLUStateFusion = _import_swiglu_fusion()
    cfg = _make_config(d_model=64)
    fusion = SwiGLUStateFusion(cfg)
    with torch.no_grad():
        fusion.down_proj.weight.zero_()
    e = torch.randn(3, 7, cfg.d_model)
    sv = torch.randn(3, 7, cfg.d_model)
    out = fusion(e, sv)
    assert torch.allclose(out, e), "residual branch broken: with down_proj=0, output != e"
    print("[OK] SwiGLUStateFusion residual structure: down_proj=0 -> out == e")


def test_swiglu_fusion_param_count():
    """At d=64, expected params: sv_proj(64*64) + gate_up_proj(128*256) + down_proj(128*64) = 4096 + 32768 + 8192 = 45056."""
    SwiGLUStateFusion = _import_swiglu_fusion()
    cfg = _make_config(d_model=64)
    fusion = SwiGLUStateFusion(cfg)
    total = sum(p.numel() for p in fusion.parameters())
    expected = 64 * 64 + (2 * 64) * (4 * 64) + (2 * 64) * 64
    assert total == expected, f"param count: expected {expected}, got {total}"
    print(f"[OK] SwiGLUStateFusion param count at d=64: {total}")


# --- dispatch + init ---


def test_dispatch_concat_fusion():
    cfg = _make_config()
    sv = StateVectorConfig(swiglu_fusion=False)
    model = StateVectorOLMo(cfg, sv)
    assert isinstance(model.state_fusion, StateFusionLayer), (
        f"expected StateFusionLayer, got {type(model.state_fusion).__name__}"
    )
    print("[OK] swiglu_fusion=False -> StateFusionLayer")


def test_dispatch_swiglu_fusion():
    from olmo.state_vector_model import SwiGLUStateFusion

    cfg = _make_config()
    sv = StateVectorConfig(swiglu_fusion=True)
    model = StateVectorOLMo(cfg, sv)
    assert isinstance(model.state_fusion, SwiGLUStateFusion), (
        f"expected SwiGLUStateFusion, got {type(model.state_fusion).__name__}"
    )
    print("[OK] swiglu_fusion=True -> SwiGLUStateFusion")


def test_swiglu_fusion_weights_initialized():
    """After construction, SwiGLU fusion weights should be non-zero (trunc_normal init applied)."""
    cfg = _make_config()
    sv = StateVectorConfig(swiglu_fusion=True)
    model = StateVectorOLMo(cfg, sv)
    # All three weight matrices should have nonzero std after init.
    for name in ["sv_proj", "gate_up_proj", "down_proj"]:
        w = getattr(model.state_fusion, name).weight
        assert w.std().item() > 1e-4, f"{name}.weight not initialized (std={w.std()})"
    print("[OK] SwiGLU fusion weights initialized (nonzero std)")


# --- in-loop fusion before block 0 (block_group_size == 1) ---


def _run_one_forward(model, batch_size=1, seq_len=4):
    """Helper: run a single forward with target_states so input_states is computed inside."""
    cfg = model.config
    input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    target_states = torch.randn(batch_size, seq_len, cfg.d_model)
    return model(input_ids, target_states=target_states)


def test_fusion_fires_exactly_once_at_layer_0():
    cfg = _make_config(n_layers=4)
    sv = StateVectorConfig(swiglu_fusion=False)
    model = StateVectorOLMo(cfg, sv)
    order = []
    model.state_fusion.register_forward_hook(lambda m, i, o: order.append("state_fusion"))
    model.transformer.blocks[0].register_forward_hook(lambda m, i, o: order.append("block_0"))
    _run_one_forward(model)
    assert order.count("state_fusion") == 1, f"expected 1 fusion call, got {order}"
    assert order.index("state_fusion") < order.index("block_0"), f"fusion must run before block 0: {order}"
    print("[OK] state_fusion called exactly once, before block 0")


def test_swiglu_fusion_end_to_end():
    """End-to-end forward with SwiGLU fusion produces finite output."""
    cfg = _make_config(n_layers=4)
    sv = StateVectorConfig(swiglu_fusion=True)
    model = StateVectorOLMo(cfg, sv)
    out = _run_one_forward(model)
    assert out.logits is not None and torch.isfinite(out.logits).all()
    print(f"[OK] SwiGLU end-to-end: logits {tuple(out.logits.shape)}")


# --- block_group_size > 1 path ---


def test_fusion_with_block_group_size_2():
    cfg = _make_config(n_layers=4)
    cfg.block_group_size = 2  # groups: [block0,block1], [block2,block3]
    sv = StateVectorConfig(swiglu_fusion=False)
    model = StateVectorOLMo(cfg, sv)
    calls = []
    model.state_fusion.register_forward_hook(lambda m, i, o: calls.append(o))
    _run_one_forward(model)
    assert len(calls) == 1, f"expected 1 fusion call (group path), got {len(calls)}"
    print("[OK] block_group_size=2: fusion fires once")


# --- CLI override wiring (build_state_config) ---
# A --state_config.swiglu_fusion override must reach the StateVectorConfig constructor, not just
# the overrides dict; otherwise every run silently trains the concat model.


def _load_train_module():
    return load_train_lift()


def test_build_state_config_propagates_swiglu():
    module = _load_train_module()
    sc = module.build_state_config({"swiglu_fusion": True})
    assert sc.swiglu_fusion is True, f"swiglu_fusion not propagated: {sc.swiglu_fusion}"
    print("[OK] build_state_config propagates the swiglu_fusion override")


def test_build_state_config_defaults():
    module = _load_train_module()
    sc = module.build_state_config({})
    assert sc.swiglu_fusion is False, f"unexpected default: swiglu_fusion={sc.swiglu_fusion}"
    print("[OK] build_state_config defaults: swiglu_fusion=False")


def test_build_state_config_raises_on_unknown_key(capsys=None):
    """An unrecognized --state_config.* key must not be silently dropped.

    A warning would go into a log nobody reads until the compute is spent, and the run would
    proceed on the default -- `--state_config.swglu_fusion=true` would train a non-SwiGLU model
    that looks clean. So it raises; see
    tests/test_state_config_logging.py::test_unknown_state_config_key_raises.
    """
    module = _load_train_module()
    try:
        module.build_state_config({"swglu_fusion": True})  # typo on purpose
    except ValueError as e:
        assert "swglu_fusion" in str(e), f"the error must name the offending key; got: {e}"
        assert "swiglu_fusion" in str(e), f"the error should suggest the near miss; got: {e}"
    else:
        raise AssertionError("an unrecognized override key must raise, not be dropped")
    print("[OK] build_state_config raises on unrecognized override key")


def main():
    test_config_defaults()
    test_get_state_config_dict_includes_new_fields()
    test_swiglu_fusion_forward_shape()
    test_swiglu_fusion_residual_structure()
    test_swiglu_fusion_param_count()
    test_dispatch_concat_fusion()
    test_dispatch_swiglu_fusion()
    test_swiglu_fusion_weights_initialized()
    test_fusion_fires_exactly_once_at_layer_0()
    test_swiglu_fusion_end_to_end()
    test_fusion_with_block_group_size_2()
    test_build_state_config_propagates_swiglu()
    test_build_state_config_defaults()
    test_build_state_config_raises_on_unknown_key()
    print("\nAll Task 1+2+3+4+5+6+7 tests passed.")


if __name__ == "__main__":
    main()
