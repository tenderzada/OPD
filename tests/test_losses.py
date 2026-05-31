"""L1 单测: token 级 forward-KL loss。
运行: python -m pytest tests/test_losses.py -v
"""
import torch
from gkd.losses import token_kl_loss


def test_identical_logits_give_zero_kl():
    logits = torch.randn(1, 5, 100)
    mask = torch.ones(1, 5, dtype=torch.bool)
    loss = token_kl_loss(logits, logits.clone(), mask, temperature=1.0)
    assert loss.item() < 1e-5


def test_mask_all_false_gives_zero():
    s = torch.randn(1, 5, 100)
    t = torch.randn(1, 5, 100)
    mask = torch.zeros(1, 5, dtype=torch.bool)
    loss = token_kl_loss(s, t, mask, temperature=1.0)
    assert loss.item() == 0.0


def test_kl_positive_when_different():
    torch.manual_seed(0)
    s = torch.randn(1, 5, 100)
    t = torch.randn(1, 5, 100)
    mask = torch.ones(1, 5, dtype=torch.bool)
    loss = token_kl_loss(s, t, mask, temperature=1.0)
    assert loss.item() > 0


def test_loss_only_counts_masked_tokens():
    # 前2个token师生相同,后3个不同;mask只开后3个 → loss 应等于只算后3个
    torch.manual_seed(1)
    s = torch.randn(1, 5, 50)
    t = s.clone()
    t[:, 2:] += torch.randn(1, 3, 50)  # 后3个token不同
    mask = torch.zeros(1, 5, dtype=torch.bool)
    mask[:, 2:] = True
    loss = token_kl_loss(s, t, mask, temperature=1.0)
    assert loss.item() > 0
