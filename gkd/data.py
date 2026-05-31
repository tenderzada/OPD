"""训练输入数据集。纯逻辑,可本地 pytest(L1)。

监督信号来自教师而非标签,故蒸馏只需要"输入"(question/文本),不需要 answer。
支持两种输入:
  - .jsonl: 每行一个 dict,取 "question" 字段(GSM8K 格式)
  - 其他:  按空行分隔的纯文本段落(旧格式,向后兼容)
"""
import json

from torch.utils.data import Dataset

from gkd.prompts import load_segments


class TextDataset(Dataset):
    def __init__(self, path: str, field: str = "question"):
        if path.endswith(".jsonl"):
            self.items = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    self.items.append(rec[field])
        else:
            self.items = load_segments(path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]
