"""Prompt 构造与对话模板预处理。

- build_prompt / load_segments: 纯逻辑,可本地 pytest(L1)。
- preprocess_qwen: 从 siglip_qwen3_inference.LLavaNext.preprocess_qwen 抽取为独立函数,
  师生共用。重度依赖 LLaVA 运行时符号(IMAGE_TOKEN_INDEX 等),需 PYTHONPATH
  指向 tiny-mllm 的 LLaVA_NeXT;故仅在开发机环境可运行(L2)。
"""
import re
from typing import List

import torch


def build_prompt(template: str, content: str, base_date: str) -> str:
    """把抽取指令模板里的 {content}/{base_date} 占位符替换为实际值。

    与 graph_extraction_eval.py 的 build_prompt 行为一致。
    """
    return template.replace("{content}", content).replace("{base_date}", base_date)


def load_segments(path: str) -> List[str]:
    """按空行分隔读取文本段落。与 eval 脚本 load_segments 行为一致。"""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    segments = re.split(r"\n\n+", text.strip())
    return [s.strip() for s in segments if s.strip()]


def preprocess_qwen(sources, tokenizer, has_image: bool = False, max_len: int = 2048,
                    system_message: str = "You are a helpful assistant.") -> torch.Tensor:
    """对话模板预处理,产出 input_ids。

    从 siglip_qwen3_inference.py 的 LLavaNext.preprocess_qwen 原样抽取(去掉 self),
    保证训练时的输入构造与评测时完全一致——这是训练/推理对齐的关键。

    依赖 LLaVA 运行时符号(运行时由 PYTHONPATH 提供):
        from llava.constants import IMAGE_TOKEN_INDEX
    末尾 `input_ids[-1][:-2]` 去掉 <|im_end|>\\n,为 assistant 续写留位。
    """
    # 运行时导入,避免本地(无 LLaVA)导入即失败
    from llava.constants import IMAGE_TOKEN_INDEX

    roles = {"human": "user", "gpt": "assistant"}

    if has_image:
        tokenizer.add_tokens(["<image>"], special_tokens=True)

    image_token_index = tokenizer.convert_tokens_to_ids("<image>")
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    nl_tokens = tokenizer("\n").input_ids

    chat_template = (
        "{% for message in messages %}"
        "{{'<|im_start|>' + message['role'] + '\n' + (message['content'] or '') + '<|im_end|>' + '\n'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    tokenizer.chat_template = chat_template

    input_ids = []

    # 自动判断输入结构(单条 / 批量)
    if isinstance(sources, list) and len(sources) > 0 and isinstance(sources[0], list):
        batch_sources = sources
    elif isinstance(sources, list) and isinstance(sources[0], dict):
        batch_sources = [sources]
    elif isinstance(sources, dict):
        batch_sources = [[sources]]
    else:
        raise ValueError(f"Unsupported source format: {type(sources)}")

    for source in batch_sources:
        if len(source) == 0:
            continue
        if roles.get(source[0].get("from", ""), "user") != roles["human"]:
            source = source[1:]

        input_id = []
        for conv in source:
            role = conv.get("role", conv.get("from", "human"))
            content = conv.get("content", conv.get("value", ""))
            if content is None:
                content = ""

            role = roles.get(role, role)
            encode_id = tokenizer.apply_chat_template([{"role": role, "content": content}])

            for idx, eid in enumerate(encode_id):
                if eid == tokenizer.convert_tokens_to_ids("<image>"):
                    encode_id[idx] = IMAGE_TOKEN_INDEX

            input_id += encode_id

        input_id = input_id[-max_len:]
        input_ids.append(input_id)

    # 去掉最后的 <|im_end|> 和 \n 两个 token,为 assistant 续写留位
    input_ids[-1] = input_ids[-1][:-2]
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    return input_ids
