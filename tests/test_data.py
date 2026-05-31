"""L1 单测: TextDataset(纯文本 + GSM8K jsonl 两种输入)。
运行: python -m pytest tests/test_data.py -v
"""
import json

from gkd.data import TextDataset


def test_dataset_plaintext(tmp_path):
    f = tmp_path / "tr.txt"
    f.write_text("a\n\nb\n\nc", encoding="utf-8")
    ds = TextDataset(str(f))
    assert len(ds) == 3
    assert ds[0] == "a"
    assert ds[2] == "c"


def test_dataset_jsonl_question_field(tmp_path):
    f = tmp_path / "gsm8k.jsonl"
    rows = [
        {"question": "1+1=?", "answer": "two\n#### 2", "gold": "2"},
        {"question": "2+2=?", "answer": "four\n#### 4", "gold": "4"},
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ds = TextDataset(str(f))
    assert len(ds) == 2
    assert ds[0] == "1+1=?"
    assert ds[1] == "2+2=?"
