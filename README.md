# On-Policy Distillation (GKD MVP)

半 on-policy GKD 蒸馏:把 1.8B `llava-qwen3` 教师蒸馏进 0.7B 学生。
**本次目标 = 跑通工程闭环,不追求蒸馏效果。**

**任务 = GSM8K 数学推理**(2026-05-30 从图谱抽取转向)。
依据 paper arxiv 2604.13016 (github.com/thunlp/OPD):同族 Qwen3 做 OPD 用数学推理,同设定。
换数学的好处:有标准答案可自动判分,数据集现成(HF GSM8K),绕开图谱抽取那套坏掉的 eval。

设计/计划文档:`D:\PersonalNotes\2026-05-30-onpolicy-distill-gkd-mvp-{design,plan}.md`

---

## 执行流程(开发机)

```bash
WD=/mnt/cloudml-dev-largeml-1/root/largelm-dev1/dl_work/jiaochen/onpolicy_distill_v1

# 步骤1: 开发机联网时,下载 GSM8K 落本地(只需一次)
cd $WD && python prepare_gsm8k.py --out_dir data --train_n 500 --test_n 200
# 产出 data/gsm8k_train.jsonl(蒸馏输入) 和 data/gsm8k_test.jsonl(评测)

# 步骤2: L1 本地逻辑单测
python -m pytest tests/ -v

# 步骤3: 提交 CloudML 自定义任务(入口命令),用之前能跑通 qwen3 eval 的镜像:
#   cd /mnt/.../jiaochen/onpolicy_distill_v1 && bash run_distill.sh
```

run_distill.sh 三步:GSM8K baseline 评测 → GKD 蒸馏训练 → 训练后评测。
成功判据:训练跑完无崩溃、loss 有下降趋势、训练后 ckpt 能评测出 accuracy。

---

## 环境(Task0 待开发机确认的项,用 ⚠️ 标注)

- **学生**:`/mnt/hyperai-public/BetaModels/llava-qwen3-0_6-base-0327`(0.7B,base recall 69.5%)
- **教师**:`/mnt/hyperai-public/BetaModels/llava-qwen3-base-0317`(1.8B,已确认更强)
- ⚠️ **代码库 `TINY_MLLM`**:`run_distill.sh` 暂填
  `.../jiaochen/ziyan-model-0303/tiny-mllm-main`(eval_3 用的同一个 llava-qwen3 库)。
  **开发机上确认该路径存在且能 import llava**,否则改成实际路径。
- ⚠️⚠️ **`preprocess_qwen` 一致性(关键)**:`gkd/prompts.py` 里的 `preprocess_qwen` 是从
  `tiny-mllm-llava_mimo/.../playground/siglip_qwen3_inference.py` 抽取的。但 eval 实际用的是
  `$TINY_MLLM/.../playground/siglip_qwen3_inference.py`。**两者若不同,训练/评测输入构造会不对齐。**
  开发机上务必 `diff` 这两个文件的 `preprocess_qwen` 方法;若有差异,以 `$TINY_MLLM` 里的版本为准
  覆盖 `gkd/prompts.py` 的 `preprocess_qwen`(其余 build_prompt/load_segments 不受影响)。
- ⚠️ **镜像**:用之前能跑通 qwen3 eval 的镜像。提交任务时选对镜像。
- ⚠️ **训练数据 `train_texts.txt`**:当前仅 5 段**占位样例**,用于跑通流程。
  正式跑前替换为几百段中文对话(**不得与 `data-jiaochen-0527.txt` 的 25 段测试集重叠**)。

## 文件

```
train_gkd.py            # DDP 训练主循环
gkd/                    # losses(KL) / data / prompts(含preprocess_qwen) / model_utils / sampling
gkd_config.json         # 正式config(total_steps=50)
gkd_config_smoke.json   # 冒烟config(total_steps=2, max_new_tokens=64)
run_distill.sh          # 入口: 评测前→8卡训练→评测后
graph_extraction_eval.py            # 复用的评测脚本
prompt_entity_extraction_short.txt  # 复用的prompt
data-jiaochen-0527.txt / ground_truth.json  # 25段测试集(仅评测,勿入训练)
train_texts.txt         # 训练输入(≠测试集)
tests/                  # L1 本地单测
results/                # 训练日志 / ckpt / 前后metrics / SUMMARY.md
```

## 在开发机上的执行顺序

### 1. L1 本地逻辑单测(任意带 torch+pytest 的环境)
```bash
cd onpolicy_distill_v1
python -m pytest tests/ -v
# 预期: test_prompts / test_losses / test_data / test_smoke_dummy 全 PASS
```

### 2. L2 单卡冒烟(开发机 1 卡,验证真模型加载+1步训练)
```bash
export PYTHONPATH=$TINY_MLLM:$TINY_MLLM/LLaVA_NeXT:$TINY_MLLM/LLaVA_NeXT/playground:$PWD
# 2a. 师生加载
python -c "
from gkd.model_utils import load_student, load_teacher
ts,s=load_student('$STUDENT','cuda:0'); tt,t=load_teacher('$TEACHER','cuda:0')
print('student trainable:', sum(p.requires_grad for p in s.parameters()))
print('teacher trainable:', sum(p.requires_grad for p in t.parameters()))
"
# 预期: 学生 trainable>0, 教师 ==0, 无OOM

# 2b. 单卡 2 步训练
torchrun --nproc_per_node=1 train_gkd.py --config gkd_config_smoke.json
# 预期: results/train_log_smoke.jsonl 有2行, loss有限数, 无报错
```

### 3. L3 完整跑(CloudML 提交 8 卡任务)
入口命令:
```
cd /mnt/cloudml-dev-largeml-1/root/largelm-dev1/dl_work/jiaochen/onpolicy_distill_v1 && bash run_distill.sh
```
资源 8 卡。完成后验证成功判据:
```bash
cat results/train_log.jsonl        # ① 跑完N步无崩溃, loss趋势下降
ls results/ckpt/student_final      # ② ckpt存在
cat results/metrics_before.json results/metrics_after.json  # ③ 前后可评测
```
然后把结论写进 `results/SUMMARY.md`。

## 运行记录 / 踩坑

### 2026-05-30 首次提交失败(已修复)
任务 `t-20260530004434`,两个问题:
1. **训练前评测 recall=0、913行malformed**(假崩溃)。根因:`run_distill.sh` 在 `$WORK_DIR`
   下跑 python,而成功的 eval_3 是 **`cd $TINY_MLLM/LLaVA_NeXT` 再跑**。该自定义 LLaVA 库的
   vision tower/config 用相对当前工作目录的路径加载,工作目录错→模型加载错位→输出全乱码。
   **修复**:所有 python 执行前 `cd $RUN_CWD`($TINY_MLLM/LLaVA_NeXT),文件全用绝对路径引用,
   config 里的路径也改成绝对路径。
2. **`CUDA error: invalid device ordinal`**。根因:`--nproc_per_node=8` 写死,但容器实际可见
   GPU 数 < 8。**修复**:改为 `NPROC=$(python -c "torch.cuda.device_count()")` 自动探测。
   → 也说明"必须用满8卡"在该队列未必成立,提交时确认实际分到几张卡。

### 2026-05-30 第二次提交(GSM8K)进展与失败
任务 `t-20260530110525`:
- ✅ **baseline GSM8K = 54% (108/200)**:学生0.7B base 不弱,评测链路正常,自动判分工作。
- ✅ 训练链路在 step0 跑通:`[step 0] loss=3.9531 resp_tokens=35`,师生加载/采样/双forward/KL/反传全OK。
- ✅ GPU自动探测生效:`detected 1 visible GPU`(证实该队列实际只给1卡,非8卡)。
- ❌ **step1 崩**:`find_unused_parameters` DDP报错。根因:LLaVA的vision tower等参数(idx310-315)
  在纯文本前向不参与计算→无梯度→DDP默认报错。**修复**:DDP 加 `find_unused_parameters=True`。
- ⏱ 评测耗时:200题约19.5分钟。如需更快迭代,可临时减 test_n / max_new_tokens。

### 2026-05-30 第三次提交:跑到 step12 才崩(又进一步)
任务 `t-20260530113606`:
- ✅ `find_unused_parameters=True` 修复生效,DDP 过关,训练跑了 13 步(step0~12),loss 1.0~2.6 波动正常。
- ❌ step13 崩:`element 0 of tensors does not require grad`。根因:某步学生采样出**空 response**
  (resp_tokens=0,前面已见 15/24 这种极短值),`token_kl_loss` 的 `response_mask.sum()==0` 分支
  返回 `new_zeros(())` 常数张量(无计算图)→ backward 报错。
  **修复**(双保险):① losses.py 零分支改 `student_logits.sum()*0.0`(可导);
  ② train_gkd.py 检测到空 response 直接 skip 这步。
- 注:baseline 又跑了一遍 54%(每次都重评,耗时~19min。可考虑跳过已知baseline省时间)。

### 2026-05-31 第四次提交:训练完整跑完!仅训练后评测的环境变量bug
任务 `t-20260531...`:
- 🎉 **核心MVP达成**:训练完整跑完 50 步,`[DONE] student saved`,checkpoint 存档成功。
  - 空 response 跳过生效(step 2/16/31/34/36/38 打印 skip,不再崩)。
  - loss 整体下行:step0=7.97 → 末尾出现 0.53/0.95 等低值(step23=18.25 是 resp_tokens=1 噪声)。
  - 整条 GKD on-policy 链路在本环境跑通。
- ❌ 仅 [3/3] 训练后评测崩:`KeyError: 'LOCAL_RANK'` / `tp_plan='auto'`。根因:torchrun 训练
  设的分布式环境变量(LOCAL_RANK等)残留,后续单进程 python 评测被 transformers 误判为分布式。
  **修复**:[3/3] 评测前 `unset LOCAL_RANK RANK WORLD_SIZE ...` 清掉残留。
  (ckpt 本身是好的,纯环境变量污染)。
- 下次提交应能完整跑出 metrics_after,与 baseline 54% 对比,闭环彻底完成。

## 已知风险(见设计文档§9)
- base 学生自采样可能格式乱/重复 → MVP 不算失败,但看 train_log 的 sample 字段判断是否需 SFT 冷启动。
- 教师 forward 序列长度要吃下 prompt+response 全长(注意 preprocess_qwen 的 max_len=2048)。
