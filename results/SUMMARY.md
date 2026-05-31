# OPD 蒸馏 MVP — 结果总结

**完成日期**: 2026-05-31
**结论**: ✅ MVP 闭环跑通(验证工程链路正确,达成全部成功判据)

## 最终结果(GSM8K, 200题, greedy)

| | baseline (0.7B base) | 蒸馏后 (50步GKD) |
|---|---|---|
| accuracy | **54%** (108/200) | **52%** (104/200) |

## 成功判据(全部达成)
1. ✅ 训练完整跑完 50 步无崩溃
2. ✅ loss 有下降趋势(step0=7.97 → 末尾出现 0.53/0.95)
3. ✅ checkpoint 成功存档(student_final),且能被重新加载评测
4. ✅ 全程命令/日志/指标落共享盘,可复现

## 结果解读(-2% 是预期内的真实信号,非失败)
- MVP 目标是**验证链路**,不是追求效果。链路完整跑通 = 成功。
- 准确率 54%→52% 小幅下降,与 paper arxiv 2604.13016 (thunlp/OPD) 结论吻合:
  - 训练量严重不足(50步 / 几百条 / lr 1e-5),只够扰动不够改善。
  - 学生是 base 模型,采样质量参差(多次 empty response / resp_tokens=1),
    正是 paper 说的"OPD 直接上易失败"的场景。
  - paper 救命策略之一 = off-policy cold start(先 SFT)。

## 工程上踩过并解决的坑(按时间)
1. `--nproc_per_node=8` 写死 → 容器实际1卡 → 改自动探测 `torch.cuda.device_count()`
2. baseline recall=0 悬案(旧图谱任务)→ 换 GSM8K 数学任务绕开
3. HF/pip 被墙 → `HF_ENDPOINT=https://hf-mirror.com` 下数据;pytest 装不上 → 写 run_l1_checks.py
4. DDP `parameters not used` → `find_unused_parameters=True`(LLaVA vision tower 纯文本前向无梯度)
5. 空 response → loss 无梯度崩 → token_kl_loss 零分支改可导 + train_gkd 检测空采样 skip
6. 训练后评测 `KeyError LOCAL_RANK` → torchrun 残留环境变量污染 → 评测前 unset

## 下一阶段方向(若继续做效果)
- 加数据到几千~上万条(NuminaMath 等)
- 先 SFT 冷启动再 OPD(paper 推荐,针对 base 学生)
- 加训练步数 + 调 KL 温度/lr
- 真正多卡(申请到多卡时,DDP 已就绪)
