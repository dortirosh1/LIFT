"""TeacherModelManager.extract_logits returns full teacher logits (no grad)."""

import torch
from olmo.config import ModelConfig
from olmo.model import OLMo
from olmo.teacher_model import TeacherModelManager


def _tiny_olmo():
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, mlp_hidden_size=128,
        vocab_size=128, max_sequence_length=32, eos_token_id=0,
        rope=True, weight_tying=True, init_device="cpu",
    )
    m = OLMo(mcfg, init_params=True).eval()
    for p in m.parameters():
        p.requires_grad = False
    return m, mcfg


def test_extract_logits_matches_forward_and_no_grad():
    TeacherModelManager.reset()
    mgr = TeacherModelManager()              # singleton instance
    teacher, mcfg = _tiny_olmo()
    # Inject the tiny model directly (bypass checkpoint loading).
    mgr._teacher_model = teacher
    mgr._is_olmo_native = True
    mgr._device = "cpu"

    input_ids = torch.randint(0, mcfg.vocab_size, (3, 9))
    logits = mgr.extract_logits(input_ids, microbatch_size=2)

    vocab = mcfg.embedding_size or mcfg.vocab_size
    assert logits.shape == (3, 9, vocab), f"bad shape {tuple(logits.shape)}"
    assert not logits.requires_grad, "teacher logits must not require grad"

    # Equality with a direct single forward (microbatch concat must reproduce it).
    with torch.no_grad():
        ref = teacher(input_ids, use_cache=False).logits
    assert torch.allclose(logits, ref, atol=1e-5), "extract_logits != direct forward logits"
    print(f"[OK] extract_logits shape {tuple(logits.shape)}, no-grad, matches forward")
    TeacherModelManager.reset()


def main():
    test_extract_logits_matches_forward_and_no_grad()
    print("\nAll extract_logits tests passed.")


if __name__ == "__main__":
    main()
