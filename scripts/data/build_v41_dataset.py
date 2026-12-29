#!/usr/bin/env python3
"""
Build v4.1 Unified Discrete-Bucket & Closed-Loop Daily/Work-Replan SFT Datasets
+ Leak-Free Held-Out Evaluation Set (v41_eval_300.jsonl).
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

V4_DIR = Path("/workspace/pretrain_vla/v4")
CLOSEDLOOP_PATHS = [
    V4_DIR / "v41_closedloop_p0.jsonl",
    V4_DIR / "v41_closedloop_p1.jsonl",
]
CLOSEDLOOP_FALLBACK = V4_DIR / "v41_closedloop_12k.jsonl"
REWRITTEN_PATH = V4_DIR / "v41_sft_discrete_rewritten.jsonl"

OUT_EVAL_300 = V4_DIR / "v41_eval_300.jsonl"
OUT_MIX_BALANCED = V4_DIR / "v41_sft_mix_balanced.jsonl"
OUT_MIX_BOOST = V4_DIR / "v41_sft_mix_closedloop_boost.jsonl"

VALID_BUCKETS = {"无", "大幅下降", "小幅下降", "不变", "小幅上升", "大幅上升"}
CLICHES = ["你倒是会挑时候", "丑话说前头", "不过话说回来", "上回那笔账", "让我好好想想"]
IMAGINARY_PLAYER_RE = re.compile(r"(你这小子|谢谢你|多谢你|兄弟|老弟|老哥|客官|少侠|姑娘|您这|跟你|为你|找你)")


def extract_tag(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return m.group(1).strip() if m else ""


def get_pr(row: dict) -> tuple[str, str]:
    if "prompt" in row and "response" in row:
        return row["prompt"], row["response"]
    txt = row.get("text", "")
    if "\n<response>\n" in txt:
        return txt.split("\n<response>\n", 1)
    return "", ""


def validate_row(row: dict) -> tuple[bool, str]:
    prompt, resp = get_pr(row)
    if not prompt or not resp:
        return False, "no_pr"
    for t in ("reason", "action", "state", "say"):
        if f"<{t}>" not in resp or f"</{t}>" not in resp:
            return False, f"missing_{t}"
    st = extract_tag(resp, "state")
    say = extract_tag(resp, "say")
    act = extract_tag(resp, "action")

    m = re.search(r"好感变化=([^|\s]+)", st)
    if not m or m.group(1) not in VALID_BUCKETS:
        return False, "bad_bucket"
    if "情绪=" not in st or "计划状态=" not in st:
        return False, "missing_state_fields"
    if "→" in st or "->" in st or re.search(r"(金币|银子|好感)[=＝+-]\d+", st):
        return False, "math_leak"
    if not say or len(say) < 4 or "<" in say or ">" in say:
        return False, "bad_say"

    # System-event monologue boundary check
    is_sys_event = ("【工作结果反馈】" in prompt or "【系统事件】" in prompt) and "【玩家输入】" not in prompt
    if is_sys_event:
        if m.group(1) != "无":
            return False, "sys_event_non_wu_bucket"
        if IMAGINARY_PLAYER_RE.search(say):
            return False, "sys_event_imaginary_player"

    # Faithfulness check against valid_actions if provided
    valid_acts = set(row.get("valid_actions", []))
    if valid_acts and act != "无":
        parts = [p.strip() for p in re.split(r"[;；\n]+", act) if p.strip()]
        for p in parts:
            name = re.split(r"[（(\s:：]", p, maxsplit=1)[0].strip()
            if name not in valid_acts:
                return False, "unfaithful_action"

    return True, "ok"


def main():
    rng = random.Random(20260515)
    drop_stats = Counter()

    # 1. Load & filter closed-loop rows (merge dual-GPU shards if present)
    cl_raw = []
    existing_shards = [p for p in CLOSEDLOOP_PATHS if p.exists()]
    if existing_shards:
        for p in existing_shards:
            cl_raw.extend(json.loads(l) for l in open(p, encoding="utf-8") if l.strip())
    elif CLOSEDLOOP_FALLBACK.exists():
        cl_raw = [json.loads(l) for l in open(CLOSEDLOOP_FALLBACK, encoding="utf-8") if l.strip()]
    cl_daily, cl_replan = [], []
    for r in cl_raw:
        ok, reason = validate_row(r)
        if not ok:
            drop_stats[f"cl_{reason}"] += 1
            continue
        mode = r.get("mode", "")
        if "daily" in mode:
            cl_daily.append(r)
        else:
            cl_replan.append(r)

    rng.shuffle(cl_daily)
    rng.shuffle(cl_replan)

    # Hold out 150 daily + 150 replan for leak-free eval
    eval_daily = cl_daily[:150]
    eval_replan = cl_replan[:150]
    train_daily = cl_daily[150:]
    train_replan = cl_replan[150:]
    eval_300 = eval_daily + eval_replan

    # 2. Load & filter discrete-rewritten v4 rows
    rw_raw = [json.loads(l) for l in open(REWRITTEN_PATH, encoding="utf-8") if l.strip()]
    rw_clean = []
    cliche_counts = Counter()
    CLICHE_CAP = 35
    for r in rw_raw:
        ok, reason = validate_row(r)
        if not ok:
            drop_stats[f"rw_{reason}"] += 1
            continue
        _, resp = get_pr(r)
        say = extract_tag(resp, "say")
        hit = False
        for c in CLICHES:
            if c in say:
                if cliche_counts[c] >= CLICHE_CAP:
                    hit = True
                    drop_stats[f"cliche_{c}"] += 1
                    break
                cliche_counts[c] += 1
        if hit:
            continue
        rw_clean.append(r)

    # 3. Build balanced & closedloop-boosted mixes
    mix_balanced = rw_clean + train_daily + train_replan
    rng.shuffle(mix_balanced)

    # Boosted mix: extra 0.6x closed-loop daily + replan + hard long-menu rows
    extra_daily = rng.sample(train_daily, min(len(train_daily), int(len(train_daily) * 0.6)))
    extra_replan = rng.sample(train_replan, min(len(train_replan), int(len(train_replan) * 0.6)))
    mix_boost = mix_balanced + extra_daily + extra_replan
    rng.shuffle(mix_boost)

    # Write outputs
    for path, data in [
        (OUT_EVAL_300, eval_300),
        (OUT_MIX_BALANCED, mix_balanced),
        (OUT_MIX_BOOST, mix_boost),
    ]:
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("=" * 72)
    print(f"[Build v4.1] Closed-loop raw={len(cl_raw)} -> daily={len(cl_daily)}, replan={len(cl_replan)}")
    print(f"[Build v4.1] Rewritten   raw={len(rw_raw)} -> clean={len(rw_clean)}")
    print(f"[Build v4.1] Eval 300    : {len(eval_300)} ({len(eval_daily)} daily + {len(eval_replan)} replan) -> {OUT_EVAL_300}")
    print(f"[Build v4.1] Mix Balanced: {len(mix_balanced)} -> {OUT_MIX_BALANCED}")
    print(f"[Build v4.1] Mix Boost   : {len(mix_boost)} -> {OUT_MIX_BOOST}")
    print(f"[Build v4.1] Balanced mode breakdown: {dict(Counter(r.get('mode') for r in mix_balanced))}")
    print(f"[Build v4.1] Drop stats  : {dict(drop_stats)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
