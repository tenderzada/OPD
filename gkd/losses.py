"""Token 级蒸馏损失。纯 torch 逻辑,可本地 pytest(L1)。"""
import torch
import torch.nn.functional as F


def token_kl_loss(student_logits: torch.Tensor,
                  teacher_logits: torch.Tensor,
                  response_mask: torch.Tensor,
                  temperature: float = 1.0) -> torch.Tensor:
    """蒸馏惯例的 KL(teacher || student),只在 response token 上平均。

    Args:
        student_logits: [B, T, V],学生 logits(需梯度)
        teacher_logits: [B, T, V],教师 logits(常数,no_grad)
        response_mask:  [B, T] bool,True=学生生成的 response token(参与 loss),
                        prompt 部分为 False 被排除
        temperature:    softmax 温度,loss 乘以 T^2 以保持梯度量级

    Returns:
        标量 loss。若没有任何 response token,返回 0。

    KL(teacher||student) = sum_v t_p * (t_logp - s_logp)
    让学生分布去覆盖教师分布;梯度只经 s_logp 回传到学生。
    """
    if response_mask.sum() == 0:
        # 空 response(学生采样直接结束):返回一个【可导】的0,避免 backward 报
        # "does not require grad"。乘0保证数值为0但保留计算图。
        # (train_gkd 也会在空采样时直接 skip 这步,这里是双保险)
        return (student_logits.sum() * 0.0)

    s_logp = F.log_softmax(student_logits / temperature, dim=-1)
    t_logp = F.log_softmax(teacher_logits / temperature, dim=-1)
    t_p = t_logp.exp()

    kl_per_token = (t_p * (t_logp - s_logp)).sum(dim=-1)  # [B, T]
    kl_per_token = kl_per_token * (temperature ** 2)

    masked = kl_per_token[response_mask]
    return masked.mean()
