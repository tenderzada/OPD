"""L1: 用随机 logits 验证 采样→双forward→KL→backward 形状贯通,
并确认 mask 正确隔离 prompt 区梯度。无需 GPU/真模型。
运行: python -m pytest tests/test_smoke_dummy.py -v
"""
import torch
from gkd.losses import token_kl_loss


def test_full_loop_shapes_and_backward():
    B, T, V = 1, 8, 50
    prompt_len = 3
    student_logits = torch.randn(B, T, V, requires_grad=True)
    teacher_logits = torch.randn(B, T, V)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, prompt_len:] = True

    loss = token_kl_loss(student_logits, teacher_logits, mask, temperature=1.0)
    assert loss.item() > 0
    loss.backward()

    grad = student_logits.grad
    # prompt 区梯度应为 0(被 mask 排除)
    assert torch.allclose(grad[:, :prompt_len], torch.zeros_like(grad[:, :prompt_len]))
    # response 区应有非零梯度
    assert grad[:, prompt_len:].abs().sum() > 0


def test_temperature_scaling_runs():
    B, T, V = 1, 6, 30
    s = torch.randn(B, T, V, requires_grad=True)
    t = torch.randn(B, T, V)
    mask = torch.ones(B, T, dtype=torch.bool)
    loss = token_kl_loss(s, t, mask, temperature=2.0)
    loss.backward()
    assert s.grad is not None and s.grad.abs().sum() > 0
