"""L1 逻辑自检(不依赖 pytest)。验证纯逻辑模块: prompts / losses / data / 全循环反传。
用法: cd onpolicy_distill_v1 && python run_l1_checks.py
不需要 GPU / 真模型 / 任何额外库(只要 torch)。
"""
import os
import sys
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from gkd.prompts import build_prompt, load_segments
from gkd.losses import token_kl_loss
from gkd.data import TextDataset

PASS, FAIL = 0, 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}")


print("== prompts ==")
check("build_prompt 替换 content/date",
      build_prompt("抽取:{content} 日期:{base_date}", "今天去北京", "2026-05-27")
      == "抽取:今天去北京 日期:2026-05-27")
check("build_prompt 无占位符不变",
      build_prompt("没有占位符", "x", "y") == "没有占位符")

with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "t.txt")
    with open(f, "w", encoding="utf-8") as fh:
        fh.write("段落一\n\n段落二\n\n\n段落三")
    check("load_segments 空行分隔", load_segments(f) == ["段落一", "段落二", "段落三"])

print("== losses ==")
logits = torch.randn(1, 5, 100)
mask = torch.ones(1, 5, dtype=torch.bool)
check("相同分布 KL≈0",
      token_kl_loss(logits, logits.clone(), mask, 1.0).item() < 1e-5)
mask0 = torch.zeros(1, 5, dtype=torch.bool)
check("mask全False → 0",
      token_kl_loss(torch.randn(1, 5, 100), torch.randn(1, 5, 100), mask0, 1.0).item() == 0.0)
torch.manual_seed(0)
check("不同分布 KL>0",
      token_kl_loss(torch.randn(1, 5, 100), torch.randn(1, 5, 100), mask, 1.0).item() > 0)

print("== data ==")
with tempfile.TemporaryDirectory() as d:
    # 纯文本
    f1 = os.path.join(d, "tr.txt")
    with open(f1, "w", encoding="utf-8") as fh:
        fh.write("a\n\nb\n\nc")
    ds1 = TextDataset(f1)
    check("纯文本 len/getitem", len(ds1) == 3 and ds1[0] == "a" and ds1[2] == "c")
    # GSM8K jsonl
    f2 = os.path.join(d, "g.jsonl")
    with open(f2, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"question": "1+1=?", "answer": "two\n#### 2", "gold": "2"}) + "\n")
        fh.write(json.dumps({"question": "2+2=?", "answer": "four\n#### 4", "gold": "4"}) + "\n")
    ds2 = TextDataset(f2)
    check("jsonl 取 question", len(ds2) == 2 and ds2[0] == "1+1=?" and ds2[1] == "2+2=?")

print("== 全循环反传 + mask 梯度隔离 ==")
B, T, V, plen = 1, 8, 50, 3
s = torch.randn(B, T, V, requires_grad=True)
t = torch.randn(B, T, V)
m = torch.zeros(B, T, dtype=torch.bool)
m[:, plen:] = True
loss = token_kl_loss(s, t, m, 1.0)
loss.backward()
check("loss>0", loss.item() > 0)
check("prompt区梯度为0", torch.allclose(s.grad[:, :plen], torch.zeros_like(s.grad[:, :plen])))
check("response区梯度非0", s.grad[:, plen:].abs().sum() > 0)

print(f"\n{'='*40}\n结果: {PASS} passed, {FAIL} failed\n{'='*40}")
sys.exit(1 if FAIL else 0)
