"""Pure tests for the Hinton KD loss helper kd_loss_from_logits."""


import torch
import torch.nn.functional as F
from olmo.state_vector_trainer import kd_loss_from_logits


def test_zero_when_student_equals_teacher():
    torch.manual_seed(0)
    B, T, V = 2, 6, 32
    logits = torch.randn(B, T, V)
    labels = torch.randint(0, V, (B, T - 1))
    kd = kd_loss_from_logits(logits.clone(), logits.clone(), labels, temperature=2.0, reduction="mean")
    assert kd.item() < 1e-6, f"KL should be ~0 when student==teacher, got {kd.item()}"
    print(f"[OK] student==teacher -> KD={kd.item():.2e}")


def test_masking_excludes_ignored_positions():
    torch.manual_seed(1)
    B, T, V = 1, 5, 16
    student = torch.randn(B, T, V)
    teacher = torch.randn(B, T, V)
    labels_all = torch.randint(0, V, (B, T - 1))
    labels_masked = labels_all.clone()
    labels_masked[:, 1:] = -100
    full = kd_loss_from_logits(student, teacher, labels_masked, temperature=2.0, reduction="sum")

    Temp = 2.0
    s = F.log_softmax(student[:, :-1, :].float() / Temp, dim=-1)
    t = F.softmax(teacher[:, :-1, :].float() / Temp, dim=-1)
    kl_pos = F.kl_div(s, t, reduction="none").sum(dim=-1)  # (B, T-1)
    expected = (Temp * Temp) * kl_pos[:, 0].sum()
    assert torch.allclose(full, expected, atol=1e-5), f"masking mismatch: {full} vs {expected}"
    print(f"[OK] masking: only unmasked positions contribute ({full.item():.4f})")


def test_temperature_squared_scaling():
    torch.manual_seed(2)
    B, T, V = 2, 4, 24
    student = torch.randn(B, T, V)
    teacher = torch.randn(B, T, V)
    labels = torch.zeros(B, T - 1, dtype=torch.long)  # all valid
    Temp = 3.0
    got = kd_loss_from_logits(student, teacher, labels, temperature=Temp, reduction="sum")
    s = F.log_softmax(student[:, :-1, :].float() / Temp, dim=-1)
    t = F.softmax(teacher[:, :-1, :].float() / Temp, dim=-1)
    expected = (Temp * Temp) * F.kl_div(s, t, reduction="none").sum(dim=-1).sum()
    assert torch.allclose(got, expected, atol=1e-4), f"{got} vs {expected}"
    print(f"[OK] T^2 scaling correct ({got.item():.4f})")


def test_gradients_flow_only_to_student():
    torch.manual_seed(3)
    B, T, V = 1, 4, 12
    student = torch.randn(B, T, V, requires_grad=True)
    teacher = torch.randn(B, T, V)  # no grad (frozen teacher)
    labels = torch.zeros(B, T - 1, dtype=torch.long)
    kd = kd_loss_from_logits(student, teacher, labels, temperature=2.0, reduction="mean")
    kd.backward()
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert teacher.grad is None
    print("[OK] gradient flows to student only")


def main():
    test_zero_when_student_equals_teacher()
    test_masking_excludes_ignored_positions()
    test_temperature_squared_scaling()
    test_gradients_flow_only_to_student()
    print("\nAll KD-loss tests passed.")


if __name__ == "__main__":
    main()
