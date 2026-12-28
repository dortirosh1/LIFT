"""
Model-level tests for the VSV path in StateVectorOLMo (state_source="teacher_probs").

The load-bearing test is the shift-alignment equivalence: forward(vsv_logits=...) must equal
forward(input_states=manually shifted embedded distributions) — that pins the off-by-one, the
temperature placement, and the embedding in one assertion.
"""

import torch


from olmo.config import ModelConfig
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo
from olmo.vsv import probs_from_topk_logits, topk_logits


def _model_config(weight_tying: bool = False) -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=128,
        vocab_size=128,
        embedding_size=128,
        max_sequence_length=32,
        eos_token_id=0,
        pad_token_id=1,
        rope=True,
        weight_tying=weight_tying,
        init_device="cpu",
        flash_attention=False,
    )


def _vsv_config(**kw) -> StateVectorConfig:
    base = dict(state_source="teacher_probs", vsv_top_k=8, vsv_temperature=1.0, vsv_embedding_mode="wte")
    base.update(kw)
    return StateVectorConfig(**base)


def _make_model(mcfg=None, scfg=None) -> StateVectorOLMo:
    torch.manual_seed(0)
    return StateVectorOLMo(mcfg or _model_config(), scfg or _vsv_config())


def test_vsv_mode_modules():
    model = _make_model()
    assert model.is_vsv
    assert not hasattr(model, "state_pred_head"), "VSV mode must not build a StatePredictionHead"
    assert model.vsv_embedder is not None
    assert model.state_fusion is not None, "fusion layers are unchanged in VSV mode"
    assert model.init_state is not None
    # the distill_logits baseline is a plain LM: no state modules at all
    kd = StateVectorOLMo(_model_config(), StateVectorConfig(distill_logits=True))
    assert not kd.is_vsv and kd.vsv_embedder is None and kd.state_fusion is None and kd.init_state is None
    print("[OK] VSV mode builds embedder, skips prediction head, keeps fusion + init_state")


def test_vsv_config_guards():
    for bad in (
        dict(vsv_embedding_mode="bogus"),
        dict(vsv_embedding_mode="separate"),
        dict(vsv_kd_form="renorm"),
    ):
        try:
            _make_model(scfg=_vsv_config(**bad))
            raise RuntimeError(f"should have rejected {bad}")
        except ValueError:
            pass
    try:
        StateVectorOLMo(_model_config(), StateVectorConfig(state_source="bogus"))
        raise RuntimeError("should have rejected unknown state_source")
    except ValueError:
        pass
    print("[OK] VSV config guards raise on bad modes and unknown state_source")


def test_forward_vsv_path_and_alignment():
    model = _make_model()
    model.eval()
    torch.manual_seed(3)
    B, T, V = 2, 7, 128
    input_ids = torch.randint(2, V, (B, T))
    teacher_logits = torch.randn(B, T, V) * 2.0
    vals, idx = topk_logits(teacher_logits, model.state_config.vsv_top_k)

    with torch.no_grad():
        out = model(input_ids, vsv_logits=vals, vsv_indices=idx)
    assert out.logits.shape == (B, T, V)

    # Manual reference: embed target-aligned dists, shift right, init_state at position 0.
    probs = probs_from_topk_logits(vals, model.state_config.vsv_temperature)
    with torch.no_grad():
        target_emb = model._vsv_embed(probs, idx)  # (B, T, d_model), target-aligned
        manual_inputs = torch.zeros_like(target_emb)
        manual_inputs[:, 0, :] = model.init_state
        manual_inputs[:, 1:, :] = target_emb[:, :-1, :]
        ref = model(input_ids, input_states=manual_inputs)
    assert torch.allclose(out.logits, ref.logits, atol=1e-5), \
        "vsv_logits path must equal manual shift-after-embedding reference"

    # Passing both vsv_logits and target_states must be rejected.
    try:
        model(input_ids, vsv_logits=vals, vsv_indices=idx,
              target_states=torch.zeros(B, T, model.config.d_model))
        raise RuntimeError("should have rejected vsv_logits + target_states")
    except ValueError:
        pass
    # And vsv_logits on the plain-LM (distill_logits) model must be rejected.
    sv = StateVectorOLMo(_model_config(), StateVectorConfig(distill_logits=True))
    try:
        sv(input_ids, vsv_logits=vals, vsv_indices=idx)
        raise RuntimeError("should have rejected vsv_logits on non-VSV model")
    except ValueError:
        pass
    print("[OK] forward(vsv_logits) == manual shift/embed reference; guards hold")


def test_vsv_state_from_logits_matches_composition():
    model = _make_model()
    torch.manual_seed(4)
    logits = torch.randn(2, 3, 128)
    with torch.no_grad():
        state = model.vsv_state_from_logits(logits)
        vals, idx = topk_logits(logits, model.state_config.vsv_top_k)
        ref = model._vsv_embed(probs_from_topk_logits(vals, model.state_config.vsv_temperature), idx)
    assert state.shape == (2, 3, model.config.d_model)
    assert torch.allclose(state, ref, atol=1e-6)
    print("[OK] vsv_state_from_logits == topk -> temp softmax -> embed composition")


def test_forward_autoregressive_self_feeding():
    """AR parity: forward_autoregressive must equal a manual per-token loop where the state fed
    at step t+1 is vsv_state_from_logits(logits_t) — i.e., the model feeds its own distribution."""
    model = _make_model()
    model.eval()
    torch.manual_seed(6)
    B, T = 2, 5
    input_ids = torch.randint(2, 128, (B, T))

    with torch.no_grad():
        ar_logits, final_state, _ = model.forward_autoregressive(input_ids)

        # Manual reference loop
        current_state = model.init_state.unsqueeze(0).unsqueeze(0).expand(B, 1, -1).clone()
        kv = None
        manual = []
        for pos in range(T):
            out = model(input_ids[:, pos:pos + 1], input_states=current_state,
                        past_key_values=kv, use_cache=True)
            manual.append(out.logits)
            current_state = model.vsv_state_from_logits(out.logits[:, -1:, :])
            kv = out.attn_key_values
        manual_logits = torch.cat(manual, dim=1)

    assert torch.allclose(ar_logits, manual_logits, atol=1e-5), \
        "forward_autoregressive must self-feed the model's own distribution state"
    assert torch.allclose(final_state, current_state, atol=1e-5), \
        "final_state must be vsv_state_from_logits of the last position's logits"
    print("[OK] forward_autoregressive self-feeds vsv_state_from_logits(own logits)")


def test_generate_runs_in_vsv_mode():
    model = _make_model()
    model.eval()
    torch.manual_seed(7)
    input_ids = torch.randint(2, 128, (2, 4))
    # random-init model may emit EOS and stop early, so assert bounds, not exact length
    out = model.generate(input_ids, max_steps=3, beam_size=1)
    assert out.token_ids.shape[0] == 2 and 1 <= out.token_ids.shape[-1] <= 3
    out_ar = model.generate(input_ids, max_steps=3, beam_size=1, prompt_state_mode="autoregressive")
    assert 1 <= out_ar.token_ids.shape[-1] <= 3
    print("[OK] generate() works in VSV mode (fast + autoregressive prompt modes)")


def main():
    test_vsv_mode_modules()
    test_vsv_config_guards()
    test_forward_vsv_path_and_alignment()
    test_vsv_state_from_logits_matches_composition()
    test_forward_autoregressive_self_feeding()
    test_generate_runs_in_vsv_mode()
    print("\nAll VSV model tests passed.")


if __name__ == "__main__":
    main()
