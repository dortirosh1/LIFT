"""Tests for the logits-KD fields on StateVectorConfig."""

from olmo.state_vector_model import StateVectorConfig


def test_kd_defaults_off():
    cfg = StateVectorConfig()
    assert cfg.distill_logits is False
    assert cfg.kd_temperature == 2.0
    assert cfg.kd_alpha == 0.5
    print("[OK] KD defaults: distill_logits=False, T=2.0, alpha=0.5")


def test_kd_can_enable():
    cfg = StateVectorConfig(distill_logits=True, kd_temperature=4.0, kd_alpha=0.1)
    assert cfg.distill_logits is True
    assert cfg.kd_temperature == 4.0
    assert cfg.kd_alpha == 0.1
    print("[OK] KD fields settable")


def main():
    test_kd_defaults_off()
    test_kd_can_enable()
    print("\nAll KD config tests passed.")


if __name__ == "__main__":
    main()
