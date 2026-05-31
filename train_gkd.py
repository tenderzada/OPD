"""GKD 半 on-policy 蒸馏训练主循环(DDP 编排)。

启动: torchrun --nproc_per_node=N train_gkd.py --config gkd_config.json
每个 rank 各放一份教师(frozen)+学生(DDP);仅 rank0 写日志/存档。

核心 step:
  学生 on-policy 采样 → 师生对 (prompt+response) 各 forward → token级 KL(teacher||student) → 更新学生
"""
import os
import json
import argparse

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from gkd.data import TextDataset
from gkd.prompts import build_prompt
from gkd.losses import token_kl_loss
from gkd.model_utils import load_student, load_teacher
from gkd.sampling import build_input_ids, sample_student, make_response_mask


def setup_ddp():
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size()


def log_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    local_rank, rank, world = setup_ddp()
    device = f"cuda:{local_rank}"
    is_main = (rank == 0)

    tok_s, student = load_student(cfg["student_path"], device)
    tok_t, teacher = load_teacher(cfg["teacher_path"], device)
    # 师生同族同 tokenizer;输入构造统一用学生 tokenizer tok_s

    # find_unused_parameters=True: LLaVA 的 vision tower 等参数在纯文本前向不参与计算、
    # 收不到梯度,DDP 默认会报 "parameters that were not used in producing loss"。
    # 开启后 DDP 容忍未用参数。(单卡时其实无 all-reduce 开销影响)
    student = DDP(student, device_ids=[local_rank], find_unused_parameters=True)

    with open(cfg["prompt_template"], encoding="utf-8") as f:
        template = f.read()

    ds = TextDataset(cfg["train_texts"])
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True)
    loader = DataLoader(ds, batch_size=cfg["batch_size_per_gpu"], sampler=sampler)

    opt = torch.optim.AdamW(student.parameters(), lr=cfg["lr"])

    if is_main:
        os.makedirs(cfg["save_dir"], exist_ok=True)
        os.makedirs(os.path.dirname(cfg["log_file"]) or ".", exist_ok=True)
        open(cfg["log_file"], "w").close()  # 清空日志

    step = 0
    student.train()
    epoch = 0
    while step < cfg["total_steps"]:
        sampler.set_epoch(epoch)
        epoch += 1
        for seg in loader:
            seg = seg[0]  # batch_size_per_gpu=1
            prompt = build_prompt(template, seg, cfg["base_date"])
            input_ids = build_input_ids(tok_s, prompt, device)

            # on-policy 采样(MVP 每步采样;后续可按 resample_every_k_steps 缓存复用)
            full_ids, prompt_len = sample_student(
                student.module, input_ids,
                cfg["max_new_tokens"], cfg["sample_temperature"])
            resp_mask = make_response_mask(full_ids, prompt_len)

            # 空 response(学生采样直接结束,resp_tokens=0):没有可学信号,直接跳过这步,
            # 否则 loss 无梯度会让 backward 报 "does not require grad"。
            if resp_mask.sum().item() == 0:
                if is_main:
                    print(f"[step {step}] skip: empty response", flush=True)
                step += 1
                if step >= cfg["total_steps"]:
                    break
                continue

            attn = torch.ones_like(full_ids)
            # 纯文本任务 has_image=False。若底层 LLaVA forward 在 images=None 时报错,
            # L2 冒烟会暴露——届时按该模型 forward 签名补 images=None/空 的处理(见 README 风险)。
            s_logits = student(input_ids=full_ids, attention_mask=attn).logits
            with torch.no_grad():
                t_logits = teacher(input_ids=full_ids, attention_mask=attn).logits

            loss = token_kl_loss(s_logits, t_logits, resp_mask, cfg["kl_temperature"])

            opt.zero_grad()
            loss.backward()
            opt.step()

            if is_main and step % cfg["log_every"] == 0:
                sample_txt = tok_s.decode(full_ids[0, prompt_len:], skip_special_tokens=True)
                log_jsonl(cfg["log_file"], {
                    "step": step,
                    "loss": float(loss.item()),
                    "lr": cfg["lr"],
                    "resp_tokens": int(resp_mask.sum().item()),
                    "sample": sample_txt[:200],
                })
                print(f"[step {step}] loss={loss.item():.4f} resp_tokens={int(resp_mask.sum().item())}", flush=True)

            step += 1
            if step >= cfg["total_steps"]:
                break

    if is_main:
        save_path = os.path.join(cfg["save_dir"], "student_final")
        student.module.save_pretrained(save_path)
        tok_s.save_pretrained(save_path)
        print(f"[DONE] student saved to {save_path}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
