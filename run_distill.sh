#!/bin/bash
# GKD on-policy 蒸馏 MVP 入口命令(数学推理任务 / GSM8K)。
# CloudML 入口命令填:
#   cd /mnt/cloudml-dev-largeml-1/root/largelm-dev1/dl_work/jiaochen/onpolicy_distill_v1 && bash run_distill.sh
#
# 前置(开发机联网时跑一次,把GSM8K落本地):
#   cd <onpolicy_distill_v1> && python prepare_gsm8k.py --out_dir data --train_n 500 --test_n 200
set -e

WORK_DIR=/mnt/cloudml-dev-largeml-1/root/largelm-dev1/dl_work/jiaochen/onpolicy_distill_v1
TINY_MLLM=/mnt/cloudml-dev-largeml-1/root/largelm-dev1/dl_work/jiaochen/ziyan-model-0303/tiny-mllm-main
RUN_CWD=$TINY_MLLM/LLaVA_NeXT   # 在此目录下执行(对齐之前能跑通的 eval)

STUDENT=/mnt/hyperai-public/BetaModels/llava-qwen3-0_6-base-0327

export PYTHONPATH=$TINY_MLLM:$TINY_MLLM/LLaVA_NeXT:$TINY_MLLM/LLaVA_NeXT/playground:$WORK_DIR
mkdir -p $WORK_DIR/results

# [1/3] baseline 评测已跳过 —— 已知 54% 并存档在 results/metrics_before.json(2026-05-30 任务)。
# 重跑只是浪费 ~19 分钟。如需重新评 baseline,取消下面注释。
echo "=========================================="
echo "[1/3] 跳过 baseline 评测 (已知 54%, 见 metrics_before.json)"
echo "=========================================="
# cd $RUN_CWD
# python $WORK_DIR/eval_gsm8k.py \
#     --model_path "$STUDENT" \
#     --prompt_template $WORK_DIR/prompt_math.txt \
#     --test_file $WORK_DIR/data/gsm8k_test.jsonl \
#     --output_file $WORK_DIR/results/eval_before.jsonl \
#     --temperature 0.0 --max_new_tokens 512
# cp $WORK_DIR/results/eval_before_metrics.json $WORK_DIR/results/metrics_before.json

echo "=========================================="
echo "[2/3] GKD 蒸馏训练 (DDP, 自动探测GPU数)"
echo "=========================================="
NPROC=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)
if [ -z "$NPROC" ] || [ "$NPROC" -lt 1 ]; then NPROC=1; fi
echo "[INFO] detected $NPROC visible GPU(s), launching torchrun --nproc_per_node=$NPROC"
cd $RUN_CWD
torchrun --nproc_per_node=$NPROC $WORK_DIR/train_gkd.py --config $WORK_DIR/gkd_config.json

echo "=========================================="
echo "[3/3] 训练后评测 (蒸馏后学生 在 GSM8K)"
echo "=========================================="
# 清掉 torchrun 残留的分布式环境变量,否则 transformers 误判为分布式环境,
# 试图初始化 torch.distributed 而报 KeyError: 'LOCAL_RANK' / tp_plan='auto'。
unset LOCAL_RANK RANK WORLD_SIZE MASTER_ADDR MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_NAME OMP_NUM_THREADS TORCHELASTIC_RESTART_COUNT TORCHELASTIC_MAX_RESTARTS TORCHELASTIC_RUN_ID
cd $RUN_CWD
python $WORK_DIR/eval_gsm8k.py \
    --model_path $WORK_DIR/results/ckpt/student_final \
    --prompt_template $WORK_DIR/prompt_math.txt \
    --test_file $WORK_DIR/data/gsm8k_test.jsonl \
    --output_file $WORK_DIR/results/eval_after.jsonl \
    --temperature 0.0 --max_new_tokens 512
cp $WORK_DIR/results/eval_after_metrics.json $WORK_DIR/results/metrics_after.json

echo "=========================================="
echo "[DONE] GSM8K 前后准确率对比:"
echo "  before: $WORK_DIR/results/metrics_before.json"
echo "  after:  $WORK_DIR/results/metrics_after.json"
echo "=========================================="
