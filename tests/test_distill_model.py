"""StateVectorOLMo in distill_logits mode is a plain OLMo: no state modules, plain logits."""

import torch

from olmo.config import ModelConfig
from olmo.model import OLMo
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo


def _make_model_config(d_model=64, n_layers=2):
    return ModelConfig(
        d_model=d_model, n_heads=4, n_layers=n_layers, mlp_hidden_size=d_model * 2,
        vocab_size=128, max_sequence_length=32, eos_token_id=0,
        rope=True, weight_tying=True, init_device="cpu",
    )


def test_kd_model_has_base_olmo_param_set():
    mcfg = _make_model_config()
    base = OLMo(mcfg, init_params=True)
    base_names = set(n for n, _ in base.named_parameters())

    kd = StateVectorOLMo(mcfg, StateVectorConfig(distill_logits=True), init_params=True)
    kd_names = set(n for n, _ in kd.named_parameters())

    assert kd.state_fusion is None
    assert kd.vsv_embedder is None
    assert kd.init_state is None
    assert kd_names == base_names, f"KD model param set differs from base OLMo: {kd_names ^ base_names}"
    print(f"[OK] KD model param set == base OLMo ({len(kd_names)} params, no state modules)")


def test_kd_forward_returns_logits():
    mcfg = _make_model_config()
    kd = StateVectorOLMo(mcfg, StateVectorConfig(distill_logits=True), init_params=True)
    kd.eval()
    input_ids = torch.randint(0, mcfg.vocab_size, (2, 8))
    out = kd(input_ids=input_ids)
    assert out.logits.shape == (2, 8, mcfg.embedding_size or mcfg.vocab_size)
    print(f"[OK] KD forward: logits {tuple(out.logits.shape)}")


def test_vsv_model_unchanged_when_not_distilling():
    mcfg = _make_model_config()
    sv = StateVectorOLMo(mcfg, StateVectorConfig(distill_logits=False, vsv_top_k=8), init_params=True)
    assert sv.state_fusion is not None
    assert sv.vsv_embedder is not None
    assert sv.init_state is not None
    input_ids = torch.randint(0, mcfg.vocab_size, (2, 8))
    vals, idx = torch.randn(2, 8, 8), torch.randint(0, mcfg.vocab_size, (2, 8, 8))
    out = sv(input_ids=input_ids, vsv_logits=vals, vsv_indices=idx)
    assert out.logits.shape == (2, 8, mcfg.embedding_size or mcfg.vocab_size)
    print("[OK] VSV mode unchanged: state modules present")
