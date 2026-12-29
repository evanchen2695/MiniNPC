#!/usr/bin/env python3
"""
Fast 35B vLLM <state> Discrete-Bucket Rewriter (Runs on PRO 6000 GPU 1):
Upgrades 35,000 stratified rows from v4_sft_train.jsonl so <state> strictly follows
the Production Game-Engine Discrete Bucket Contract:
  好感变化=<无|大幅下降|小幅下降|不变|小幅上升|大幅上升> | 情绪=<简短情绪> | 计划状态=<简短推进/决策状态>
ZERO arithmetic hallucination (no 金币=20->20 or 好感+8->41)!
"""

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from vllm import LLM, SamplingParams

MODEL_PATH = "/workspace/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e"
V4_SFT = Path("/workspace/pretrain_vla/v4/v4_sft_train.jsonl")
OUT_PATH = Path("/workspace/pretrain_vla/v4/v41_sft_discrete_rewritten.jsonl")

VALID_BUCKETS = {"无", "大幅下降", "小幅下降", "不变", "小幅上升", "大幅上升"}

SYS_PROMPT = (
    "你是游戏AI状态字段标准化助手。请把给定的旧<state>改写为严格单行离散档位格式：\n"
    "好感变化=<无|大幅下降|小幅下降|不变|小幅上升|大幅上升> | 情绪=<2~8字情绪> | 计划状态=<6~24字当前决策/推进状态>\n"
    "硬性要求：\n"
    "1. 只输出这一行纯中文内容，绝对不要输出<state>标签、引号或多余解释；\n"
    "2. 若场景无玩家互动/纯自主规划，好感变化写 `无`；若有玩家互动，严格从 {大幅下降, 小幅下降, 不变, 小幅上升, 大幅上升} 选一档；\n"
    "3. 绝对禁止出现具体数值加减或箭头（禁止 +3、-5、→、->、金币=xx），数值全交由游戏引擎结算！"
)


def build_chatml(u: str) -> str:
    return (
        f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{u}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def clean_state(raw: str) -> str | None:
    s = raw.strip()
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    s = re.sub(r"</?state>", "", s).strip().splitlines()[0].strip().strip('"').strip("'")
    m = re.search(r"好感变化=([^|\s]+)", s)
    if not m or m.group(1) not in VALID_BUCKETS:
        return None
    if "情绪=" not in s or "计划状态=" not in s:
        return None
    if "→" in s or "->" in s or len(s) < 16 or len(s) > 100:
        return None
    return s


def select_stratified(n_target: int = 36000) -> list[dict]:
    rng = random.Random(202605)
    rows = [json.loads(l) for l in open(V4_SFT, encoding="utf-8") if l.strip()]
    rng.shuffle(rows)
    buckets = {}
    for r in rows:
        buckets.setdefault(r.get("mode", "other"), []).append(r)
    quotas = {
        "v32_minimal_pair": 10000,
        "v32_multiturn": 10000,
        "social_matrix": 4500,
        "dynamic_replan": 4500,
        "daily_plan": 4000,
        "pure_chat_or_noact": 3000,
    }
    sel = []
    for k, q in quotas.items():
        arr = buckets.get(k, [])
        # Prioritize long-menu rows inside v3.1 modes
        if k in ("social_matrix", "dynamic_replan", "daily_plan"):
            arr.sort(key=lambda x: len(x.get("valid_actions", [])), reverse=True)
            half = q // 2
            pick = arr[:half] + rng.sample(arr[half:], min(q - half, max(0, len(arr) - half)))
            sel.extend(pick)
        else:
            sel.extend(arr[:q])
    rng.shuffle(sel)
    print(f"[Select Stratified] total={len(sel)} modes={dict(Counter(r.get('mode') for r in sel))}", flush=True)
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_target", type=int, default=36000)
    args = ap.parse_args()

    rows = select_stratified(args.n_target)
    done_n = sum(1 for l in open(OUT_PATH, encoding="utf-8") if l.strip()) if OUT_PATH.exists() else 0
    if done_n >= len(rows):
        print(f"[Rewrite State] Already done ({done_n}/{len(rows)}).", flush=True)
        return

    print(f"[Rewrite State] Loading Qwen4-35B-A3B-FP8 (resume={done_n}/{len(rows)})...", flush=True)
    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        language_model_only=True,
        dtype="auto",
        gpu_memory_utilization=0.90,
        max_model_len=1536,
        max_num_seqs=512,
        enable_prefix_caching=True,
    )
    sp = SamplingParams(temperature=0.25, top_p=0.9, max_tokens=80, stop=["\n", "<|im_end|>"])

    batch_size = 1024
    kept = done_n
    fallback = 0
    t0 = time.time()

    with open(OUT_PATH, "a", encoding="utf-8") as fout:
        for i in range(done_n, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            prompts = []
            for r in batch:
                mode = r.get("mode", "")
                old_st = (r.get("state") or "").strip()[:100]
                act = (r.get("action") or "无").strip()[:60]
                rsn = (r.get("reason") or "").strip()[:100]
                say = (r.get("say") or "").strip()[:80]
                has_player = "【玩家输入】" in r["prompt"] or mode in ("v32_minimal_pair", "v32_multiturn", "social_matrix", "pure_chat_or_noact")
                u = (
                    f"是否有玩家互动：{'是' if has_player else '否'}\n"
                    f"思考决策：{rsn}\n"
                    f"执行动作：{act}\n"
                    f"旧state：{old_st}\n"
                    f"台词：{say}\n"
                    "请输出标准化后的单行离散档位state："
                )
                prompts.append(build_chatml(u))

            outs = llm.generate(prompts, sp, use_tqdm=False)
            for r, o in zip(batch, outs):
                ns = clean_state(o.outputs[0].text)
                if ns is None:
                    fallback += 1
                    has_player = "【玩家输入】" in r["prompt"]
                    bkt = "不变" if has_player else "无"
                    ns = f"好感变化={bkt} | 情绪=沉稳 | 计划状态=按当前决策推进"
                new_resp = re.sub(r"<state>.*?</state>", f"<state>{ns}</state>", r["response"], count=1, flags=re.S)
                nr = dict(r)
                nr["state"] = ns
                nr["response"] = new_resp
                fout.write(json.dumps(nr, ensure_ascii=False) + "\n")
                kept += 1
            fout.flush()
            el = time.time() - t0
            rate = (kept - done_n) / max(el, 1e-3)
            rem = (len(rows) - kept) / max(rate, 1e-3)
            print(f"[Rewrite State] {kept}/{len(rows)} ({100*kept/len(rows):.1f}%) | {rate:.1f} rows/s | fallback={fallback} | ETA={rem/60:.1f}m", flush=True)

    print(f"[Rewrite State DONE] Saved {kept} rows -> {OUT_PATH} (fallback={fallback})", flush=True)


if __name__ == "__main__":
    main()
