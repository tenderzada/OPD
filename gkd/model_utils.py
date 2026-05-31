"""师生模型加载封装。复用 tiny-mllm 的 load_pretrained_model。

依赖 LLaVA 运行时(PYTHONPATH 指向 tiny-mllm 的 LLaVA_NeXT),仅开发机可运行(L2)。
签名对照 siglip_qwen3_inference.py:35 的实际调用:
    load_pretrained_model(model_path, model_base, model_name, attn_implementation=...)
其中 model_name 由 get_model_name_from_path(model_path) 推断,不是字面量。
"""


def _load(model_path: str, device: str, attn_implementation: str = "sdpa"):
    # 运行时导入,避免本地(无 LLaVA)导入即失败
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path
    from llava.utils import disable_torch_init

    disable_torch_init()
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, ctx_len = load_pretrained_model(
        model_path, None, model_name, attn_implementation=attn_implementation
    )
    model.to(device)
    return tokenizer, model, image_processor, ctx_len


def load_student(model_path: str, device: str):
    tokenizer, model, _, _ = _load(model_path, device)
    model.train()
    return tokenizer, model


def load_teacher(model_path: str, device: str):
    tokenizer, model, _, _ = _load(model_path, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tokenizer, model
