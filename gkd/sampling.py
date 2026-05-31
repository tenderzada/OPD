"""学生 on-policy 采样 + response mask 构造。

build_input_ids 复用 prompts.preprocess_qwen,与评测输入构造一致(L2 冒烟验证)。
"""
import torch

from gkd.prompts import preprocess_qwen


def build_input_ids(tokenizer, prompt: str, device):
    """用对话模板把 prompt 构造成 input_ids [1, P]。

    与 graph_extraction_eval.infer 的 messages 构造一致:
        human=prompt, gpt=None(留待学生续写)。
    """
    messages = [
        {"from": "human", "value": prompt},
        {"from": "gpt", "value": None},
    ]
    input_ids = preprocess_qwen(messages, tokenizer, has_image=False).to(device)
    return input_ids  # [1, P]


@torch.no_grad()
def sample_student(student_model, input_ids, max_new_tokens, temperature):
    """学生 on-policy 采样。返回 (full_ids [1, P+R], prompt_len)。

    采样用 student_model(已 unwrap 的 module,非 DDP wrapper)。
    """
    prompt_len = input_ids.shape[1]
    full_ids = student_model.generate(
        input_ids,
        attention_mask=torch.ones_like(input_ids),
        do_sample=True,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        use_cache=True,
    )  # [1, P+R]
    return full_ids, prompt_len


def make_response_mask(full_ids, prompt_len):
    """[1, L] bool: response 位置(prompt_len 之后)为 True。"""
    L = full_ids.shape[1]
    mask = torch.zeros(1, L, dtype=torch.bool, device=full_ids.device)
    mask[:, prompt_len:] = True
    return mask
