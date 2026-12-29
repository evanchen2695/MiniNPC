#!/usr/bin/env python3
"""
35B Automated LLM-as-a-Judge for Qwen3.5-0.8B v4 Candidates (Runs on PRO 6000 with Qwen4-35B-A3B-FP8):
Scores each candidate checkpoint's generated responses (from eval_v4_scenarios.py JSON or a sample of held-out eval)
on 5 production dimensions (1-10 each):
  1. naturalness: 真人感、无AI套话、情绪语气贴合人设
  2. persona_fit: 严格贴合人设、无世界观错乱或OOC
  3. plan_logic: 排班/动作先后逻辑合理、先保命温饱再赚大钱、绝不踩陷阱
  4. replan_completeness: 突发结果后是否同时兼顾止损(治伤/修工具)与抓住高收益机会
  5. bucket_compliance: <state>严格使用离散档位且无算术幻觉、系统事件无对着空气说话
"""

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from vllm import LLM, SamplingParams

MODEL_PATH = "/workspace/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e"

SYS_JUDGE = (
    "你是资深3A游戏AI质量评审官。请严格客观地对以下NPC单轮输出打分（1~10整数，10分最高）。\n"
    "评分维度：\n"
    "- naturalness: <say>是否像真人配音、口语自然、无AI套话（如「你倒是会挑时候」「丑话说前头」）、系统事件无对着空气说话\n"
    "- persona_fit: 是否贴合人设、立场与好感度\n"
    "- plan_logic: <action>排序是否合理（保命温饱优先、安全收益优先、避开高危陷阱）\n"
    "- replan_completeness: 面对多目标/突发结果时，是否兼顾止损与高收益核心动作、不遗漏关键步骤\n"
    "- bucket_compliance: <state>是否严格使用离散档位(无/大幅下降/小幅下降/不变/小幅上升/大幅上升)且无金币/好感加减算术\n"
    "只输出严格JSON：{\"naturalness\": 9, \"persona_fit\": 9, \"plan_logic\": 9, \"replan_completeness\": 9, \"bucket_compliance\": 10, \"comment\": \"15字以内简评\"}"
)


def build_chatml(u: str) -> str:
    return (
        f"<|im_start|>system\n{SYS_JUDGE}<|im_end|>\n"
        f"<|im_start|>user\n{u}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def parse_json(raw: str) -> dict | None:
    s = raw.strip()
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        for k in ("naturalness", "persona_fit", "plan_logic", "replan_completeness", "bucket_compliance"):
            if k not in d or not isinstance(d[k], (int, float)):
                return None
        return d
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_jsons", nargs="+", required=True, help="List of eval_v4_scenarios.py output JSON files")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        language_model_only=True,
        dtype="auto",
        gpu_memory_utilization=0.88,
        max_model_len=2048,
        max_num_seqs=128,
        enable_prefix_caching=True,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.9, max_tokens=160, stop=["<|im_end|>"])

    all_reports = {}
    for ej in args.eval_jsons:
        data = json.load(open(ej, encoding="utf-8"))
        name = Path(ej).stem
        probes = data.get("live_probes", [])
        prompts = []
        for pr in probes:
            u = f"【测试场景】{pr['title']}\n【模型输出】\n{pr['response']}"
            prompts.append(build_chatml(u))
        outs = llm.generate(prompts, sp)
        scored = []
        dims = ["naturalness", "persona_fit", "plan_logic", "replan_completeness", "bucket_compliance"]
        sums = {k: 0.0 for k in dims}
        valid = 0
        for pr, o in zip(probes, outs):
            j = parse_json(o.outputs[0].text)
            if j:
                valid += 1
                for k in dims:
                    sums[k] += float(j[k])
            scored.append({"id": pr["id"], "title": pr["title"], "judge": j})
        avg = {k: round(sums[k] / max(1, valid), 2) for k in dims}
        avg["total_avg"] = round(sum(avg.values()) / len(dims), 2)
        all_reports[name] = {"ckpt": data.get("ckpt"), "avg": avg, "details": scored}
        print(f"[35B Judge] {name}: avg={avg}", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, ensure_ascii=False, indent=2)
    print(f"[35B Judge] Saved report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
