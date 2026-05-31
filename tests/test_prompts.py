"""L1 单测: build_prompt / load_segments 纯逻辑。

注: preprocess_qwen 依赖 LLaVA 运行时,不在此处测(L2 冒烟覆盖)。
运行: python -m pytest tests/test_prompts.py -v
"""
from gkd.prompts import build_prompt, load_segments


def test_build_prompt_substitutes_content_and_date():
    template = "抽取:{content} 日期:{base_date}"
    out = build_prompt(template, "今天去了北京", "2026-05-27")
    assert out == "抽取:今天去了北京 日期:2026-05-27"


def test_build_prompt_no_placeholder_is_noop():
    out = build_prompt("没有占位符", "x", "y")
    assert out == "没有占位符"


def test_load_segments_splits_on_blank_lines(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("段落一\n\n段落二\n\n\n段落三", encoding="utf-8")
    segs = load_segments(str(f))
    assert segs == ["段落一", "段落二", "段落三"]


def test_load_segments_strips_and_drops_empty(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("\n\n  abc  \n\n\n\n  def \n\n", encoding="utf-8")
    segs = load_segments(str(f))
    assert segs == ["abc", "def"]
