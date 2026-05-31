"""下载 GSM8K 并转成本地 jsonl(开发机联网时跑一次)。

为什么要本地化:自定义任务容器从镜像干净启动,通常不能联网下 HuggingFace。
所以先在开发机(能联网)下好,落进共享盘,任务直接读本地文件。

用法(开发机上):
    python prepare_gsm8k.py --out_dir data --train_n 500 --test_n 200

产出:
    data/gsm8k_train.jsonl   # 蒸馏输入(每条: {"question":..., "answer":..., "gold":"72"})
    data/gsm8k_test.jsonl    # 评测用
"""
import argparse
import json
import os
import re


def extract_gold(answer: str):
    """抽取 GSM8K answer 末尾 '#### 数字' 的标准答案。"""
    m = re.search(r"####\s*([-\d.,]+)", answer)
    return m.group(1).replace(",", "").strip() if m else None


def dump(split_data, path, n):
    n = min(n, len(split_data)) if n > 0 else len(split_data)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            ex = split_data[i]
            rec = {
                "question": ex["question"],
                "answer": ex["answer"],
                "gold": extract_gold(ex["answer"]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[OK] wrote {n} examples to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--train_n", type=int, default=500, help="蒸馏输入题数(MVP少量), <=0 取全部")
    ap.add_argument("--test_n", type=int, default=200, help="评测题数, <=0 取全部")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")

    os.makedirs(args.out_dir, exist_ok=True)
    dump(ds["train"], os.path.join(args.out_dir, "gsm8k_train.jsonl"), args.train_n)
    dump(ds["test"], os.path.join(args.out_dir, "gsm8k_test.jsonl"), args.test_n)


if __name__ == "__main__":
    main()
