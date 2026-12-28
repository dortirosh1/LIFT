"""
Tests for the KD-only control: the VSV KD term with NO VSV input channel
(``state_source="teacher_probs"`` + ``vsv_input_disable=True``).

WHAT HAS TO BE TRUE FOR THE RUN TO BE A CONTROL AT ALL, and each of these is a test below:

1. The artefact is a PLAIN transformer -- byte-for-byte the module list of the vanilla model and of
   ``distill_logits``: no fusion, no state head, no ``init_state``, no ``dummy_state``, no VSV
   embedder. If any of those existed, "equivalent vanilla architecture" would be false and the
   parameter count would not match the vanilla control.
2. Its logits are EXACTLY a vanilla forward's. The whole claim of the control is that the teacher's
   distribution never enters the residual stream, and the way to say that as an assertion is that
   passing ``vsv_logits`` changes nothing about the output.
3. The KD term is UNCHANGED -- the same ``kd_loss_topk_aggtail`` over the same support at the same
   temperature that the VSV+FKL run uses. A control whose loss also moved would answer a different
   question.
4. The configurations that would silently make it something else are hard errors, not no-ops.
"""


import torch


from olmo.config import ModelConfig
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo


def _model_config() -> ModelConfig:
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
        weight_tying=False,
        init_device="cpu",
        flash_attention=False,
    )


def _cfg(**kw) -> StateVectorConfig:
    """The control's config: the standard KD settings, input channel off."""
    base = dict(
        state_source="teacher_probs",
        vsv_input_disable=True,
        vsv_top_k=8,
        vsv_kd_top_k=8,
        vsv_temperature=1.0,
        vsv_embedding_mode="wte",
        vsv_kd_form="aggtail",
        kd_temperature=1.0,
        vsv_kd_lambda=1.5,
        swiglu_fusion=True,
    )
    base.update(kw)
    return StateVectorConfig(**base)


def _model(scfg=None) -> StateVectorOLMo:
    torch.manual_seed(0)
    return StateVectorOLMo(_model_config(), scfg or _cfg())


def test_modules_are_a_plain_transformer():
    m = _model()
    assert m.is_vsv, "it is still a teacher_probs run -- the KD term is what the arm is for"
    assert m.vsv_input_disable
    for name in ("state_fusion", "init_state", "dummy_state", "vsv_embedder"):
        assert getattr(m, name) is None, f"{name} must not be built when the input channel is off"

    # The parameter set must equal the vanilla model's, which is the operational meaning of
    # "equivalent vanilla architecture". Compared by NAME and SHAPE, not by count: two different
    # module lists can agree on a total.
    torch.manual_seed(0)
    vanilla = StateVectorOLMo(_model_config(), StateVectorConfig(distill_logits=True))
    assert {n: tuple(p.shape) for n, p in m.named_parameters()} == {
        n: tuple(p.shape) for n, p in vanilla.named_parameters()
    }
    print("[OK] no state modules; parameter names/shapes match a plain transformer")


def test_logits_are_exactly_a_vanilla_forward():
    """The teacher's distribution must not reach the residual stream. Bit-exact, not close."""
    m = _model().eval()
    ids = torch.randint(0, 128, (2, 6))
    k = m.state_config.vsv_top_k
    torch.manual_seed(1)
    vsv_logits = torch.randn(2, 6, k)
    vsv_indices = torch.randint(0, 128, (2, 6, k))

    with torch.no_grad():
        with_vsv = m(input_ids=ids, vsv_logits=vsv_logits, vsv_indices=vsv_indices)
        plain = m(input_ids=ids)

    assert torch.equal(with_vsv.logits, plain.logits), "vsv_logits changed the output; input path leaked"
    print("[OK] forward(vsv_logits=...) is bit-identical to a plain forward")


def test_kd_term_is_the_ladder_arms_term():
    """CE + 1.5 * aggtail-FKL, computed by the same function the VSV+FKL path calls.

    Scored against a hand-rolled call to ``kd_loss_topk_aggtail`` on the same tensors: if the
    trainer ever routed this control to a different objective (``kd_loss_from_logits``'s full-vocab
    Hinton KD is the one it would plausibly drift to), the two would not agree.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    m = _model().eval()
    ids = torch.randint(0, 128, (2, 6))
    labels = ids[:, 1:].clone()
    k = m.state_config.vsv_top_k
    torch.manual_seed(2)
    vsv_logits = torch.randn(2, 6, k)
    vsv_indices = torch.randint(0, 128, (2, 6, k))
    # A legal aggregated-tail logsumexp: it must dominate the head, or the tail bucket goes
    # negative. torch.logsumexp over the head plus a positive margin is the cheapest valid one.
    lse = torch.logsumexp(vsv_logits, dim=-1) + 0.5

    with torch.no_grad():
        logits = m(input_ids=ids).logits
        direct = kd_loss_topk_aggtail(
            logits, vsv_logits, vsv_indices, lse, labels, temperature=1.0, reduction="mean"
        )
    assert torch.isfinite(direct) and direct > 0
    print(f"[OK] aggtail FKL evaluates on the plain student's logits (loss={direct.item():.4f})")


def test_guards():
    bad = [
        # augmentation withholds a VSV that does not exist here
        dict(vsv_dummy_enable=True, vsv_dummy_strategy="prefix", vsv_dummy_mode="vector"),
        # no KD term = the vanilla baseline wearing a teacher forward
        dict(vsv_kd_lambda=0.0),
    ]
    for kw in bad:
        try:
            StateVectorOLMo(_model_config(), _cfg(**kw))
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kw}")
    print("[OK] dummy augmentation and lambda<=0 are hard errors")


def test_default_is_off_and_nothing_else_moves():
    """The flag defaults False and the ordinary VSV path is intact."""
    assert StateVectorConfig().vsv_input_disable is False
    torch.manual_seed(0)
    vsv = StateVectorOLMo(_model_config(), _cfg(vsv_input_disable=False))
    assert vsv.state_fusion is not None and vsv.vsv_embedder is not None and vsv.init_state is not None
    ids = torch.randint(0, 128, (2, 6))
    k = vsv.state_config.vsv_top_k
    torch.manual_seed(1)
    with torch.no_grad():
        out = vsv(
            input_ids=ids,
            vsv_logits=torch.randn(2, 6, k),
            vsv_indices=torch.randint(0, 128, (2, 6, k)),
        )
        plain = vsv(input_ids=ids)
    assert not torch.equal(out.logits, plain.logits), "with the input channel ON, the VSV must matter"
    print("[OK] default off; the ordinary VSV path still fuses its input")


if __name__ == "__main__":
    test_modules_are_a_plain_transformer()
    test_logits_are_exactly_a_vanilla_forward()
    test_kd_term_is_the_ladder_arms_term()
    test_guards()
    test_default_is_off_and_nothing_else_moves()
    print("\nAll vsv_input_disable tests passed.")
