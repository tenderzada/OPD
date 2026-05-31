"""GSM8K 数学题评测:加载学生模型,对 test 集推理,抽取 '#### 数字' 比对算 accuracy。

替代 graph_extraction_eval.py。复用 siglip_qwen3_inference.LLavaNext 的加载/推理方式
(与之前能跑通的评测一致),所以需在 $TINY_MLLM/LLaVA_NeXT 目录下、设好 PYTHONPATH 运行。

用法:
    python eval_gsm8k.py \
        --model_path <学生模型路径或ckpt> \
        --prompt_template prompt_math.txt \
        --test_file data/gsm8k_test.jsonl \
        --output_file results/eval_xxx.jsonl \
        --max_new_tokens 512
"""
import argparse
import json
import os
import re

import torch
from tqdm import tqdm


def extract_pred(text: str):
    """从模型输出里抽最终数字答案。优先取 '#### 数字',否则取最后一个数字。"""
    m = re.search(r"####\s*([-\d.,]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return None


def load_model(model_path, temperature, max_new_tokens):
    from siglip_qwen3_inference import LLavaNext
    return LLavaNext(model_path, temperature=temperature, max_new_tokens=max_new_tokens)


def infer(model, prompt: str) -> str:
    messages = [
        {"from": "human", "value": prompt},
        {"from": "gpt", "value": None},
    ]
    input_ids = model.preprocess_qwen(messages, model.tokenizer, has_image=False).cuda()
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        output_ids = model.model.generate(
            input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            max_new_tokens=model.max_new_tokens,
            use_cache=True,
        )
    out = model.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    return out.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--prompt_template", required=True)
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    with open(args.prompt_template, encoding="utf-8") as f:
        template = f.read()

    rows = []
    with open(args.test_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"[INFO] loaded {len(rows)} test questions")

    print(f"[INFO] loading model: {args.model_path}")
    model = load_model(args.model_path, args.temperature, args.max_new_tokens)

    correct = 0
    results = []
    for ex in tqdm(rows, desc="[GSM8K] eval"):
        prompt = template.replace("{content}", ex["question"])
        raw = infer(model, prompt)
        pred = extract_pred(raw)
        gold = str(ex.get("gold", "")).replace(",", "").strip()
        ok = (pred is not None and pred == gold)
        correct += int(ok)
        results.append({
            "question": ex["question"][:80],
            "gold": gold, "pred": pred, "correct": ok,
            "raw_output": raw[:500],
        })

    acc = correct / len(rows) if rows else 0.0

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or ".", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics = {"total": len(rows), "correct": correct, "accuracy": acc}
    metrics_file = args.output_file.replace(".jsonl", "_metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*50}")
    print(f"[RESULT] GSM8K accuracy: {correct}/{len(rows)} = {acc:.2%}")
    print(f"[INFO] metrics: {metrics_file}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
