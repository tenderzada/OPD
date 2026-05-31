"""
HyperVL-0.7B-Base 图谱实体关系抽取评估脚本
"""
import argparse
import json
import os
import re
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm


TUPLE_DELIMITER = "<|#|>"
COMPLETION_DELIMITER = "<|COMPLETE|>"
BASE_DATE = "2026-05-27"


def load_model(model_path, model_base=None, temperature=0.0, max_new_tokens=1024):
    from siglip_qwen3_inference import LLavaNext
    if model_base:
        model = LLavaNext(model_path, model_base,
                          temperature=temperature, max_new_tokens=max_new_tokens)
    else:
        model = LLavaNext(model_path,
                          temperature=temperature, max_new_tokens=max_new_tokens)
    return model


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
            temperature=0.0,
            top_p=model.top_p,
            num_beams=model.num_beams,
            max_new_tokens=model.max_new_tokens,
            use_cache=True,
        )
    output = model.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    return output.strip()


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_segments(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    segments = re.split(r"\n\n+", text.strip())
    return [s.strip() for s in segments if s.strip()]


def build_prompt(template: str, content: str, base_date: str) -> str:
    return template.replace("{content}", content).replace("{base_date}", base_date)


def parse_output(raw: str) -> Tuple[List[Dict], List[Dict], int]:
    if not raw or not raw.strip():
        return [], [], 0

    body = raw.split(COMPLETION_DELIMITER)[0]
    entities = []
    relations = []
    malformed = 0

    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip().strip('"').strip() for p in line.split(TUPLE_DELIMITER)]
        if len(parts) < 4:
            malformed += 1
            continue
        head = parts[0].strip().lower()
        if head == "entity" and len(parts) >= 4:
            entities.append({"name": parts[1], "type": parts[2], "description": parts[3]})
        elif head == "relation" and len(parts) >= 5:
            relations.append({"source": parts[1], "target": parts[2], "keywords": parts[3], "description": parts[4]})
        else:
            malformed += 1

    return entities, relations, malformed


def evaluate(results: List[Dict], gt: Dict) -> Dict:
    total_entities = sum(len(r["entities"]) for r in results)
    total_relations = sum(len(r["relations"]) for r in results)
    total_malformed = sum(r["malformed_lines"] for r in results)

    gt_entities = gt["statistics"]["total_entities"]
    gt_relations = gt["statistics"]["total_relations"]

    hit_entities = 0
    total_gt_entities = 0
    for para in gt["paragraphs"]:
        pid = para["id"] - 1
        if pid >= len(results):
            continue
        pred_names = set(e["name"].lower() for e in results[pid]["entities"])
        for gt_e in para["entities"]:
            total_gt_entities += 1
            gt_name = gt_e["name"].lower()
            if gt_name in pred_names or any(gt_name in pn or pn in gt_name for pn in pred_names):
                hit_entities += 1

    recall = hit_entities / total_gt_entities if total_gt_entities > 0 else 0

    return {
        "total_entities": total_entities,
        "total_relations": total_relations,
        "total_malformed": total_malformed,
        "gt_entities": gt_entities,
        "gt_relations": gt_relations,
        "entity_ratio": total_entities / gt_entities if gt_entities > 0 else 0,
        "relation_ratio": total_relations / gt_relations if gt_relations > 0 else 0,
        "entity_recall_fuzzy": recall,
        "hit_entities": hit_entities,
        "total_gt_entities": total_gt_entities,
    }


def main():
    parser = argparse.ArgumentParser(description="HyperVL-0.7B Graph Extraction Eval")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--prompt_entity", type=str, required=True)
    parser.add_argument("--data_file", type=str, required=True)
    parser.add_argument("--ground_truth", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--base_date", type=str, default=BASE_DATE)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    args = parser.parse_args()

    print(f"[INFO] Loading HyperVL model: {args.model_path}")
    model = load_model(args.model_path, args.model_base, args.temperature, args.max_new_tokens)

    entity_template = load_prompt(args.prompt_entity)
    segments = load_segments(args.data_file)
    print(f"[INFO] Loaded {len(segments)} segments")

    with open(args.ground_truth, "r", encoding="utf-8") as f:
        gt = json.load(f)
    print(f"[INFO] GT: {gt['statistics']['total_entities']} entities, {gt['statistics']['total_relations']} relations")

    results = []
    for i, seg in enumerate(tqdm(segments, desc="[HyperVL] extraction")):
        prompt = build_prompt(entity_template, seg, args.base_date)
        raw_output = infer(model, prompt)
        entities, relations, malformed = parse_output(raw_output)
        results.append({
            "segment_id": i + 1,
            "text": seg[:100],
            "entities": entities,
            "relations": relations,
            "malformed_lines": malformed,
            "raw_output": raw_output,
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or ".", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics = evaluate(results, gt)

    print(f"\n{'='*60}")
    print(f"[RESULT] HyperVL-0.7B-Base")
    print(f"  Segments:     {len(results)}")
    print(f"  Pred Entities: {metrics['total_entities']} (GT: {metrics['gt_entities']}, ratio: {metrics['entity_ratio']:.2f})")
    print(f"  Pred Relations: {metrics['total_relations']} (GT: {metrics['gt_relations']}, ratio: {metrics['relation_ratio']:.2f})")
    print(f"  Malformed:    {metrics['total_malformed']}")
    print(f"  Entity Recall: {metrics['hit_entities']}/{metrics['total_gt_entities']} = {metrics['entity_recall_fuzzy']:.2%}")
    print(f"{'='*60}")

    metrics_file = args.output_file.replace(".jsonl", "_metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Metrics saved to: {metrics_file}")
    print(f"[INFO] Results saved to: {args.output_file}")


if __name__ == "__main__":
    main()
