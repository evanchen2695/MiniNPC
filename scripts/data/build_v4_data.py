#!/usr/bin/env python3
"""
Build v4 datasets for Qwen3.5-0.8B-Base:
  1. Mid-training (domain annealing) text corpus (~30-50M tokens of Chinese roleplay,
     game NPC dialogue, and long-form narrative prose) -> v4_midtrain.jsonl
  2. Anti-cliché unified SFT dataset (~87.5K rows from v33_sft_train.jsonl with
     over-represented clichés capped) -> v4_sft_train.jsonl
"""

import glob
import json
import random
from pathlib import Path

V4_DIR = Path("/workspace/pretrain_vla/v4")
V33_TRAIN = Path("/workspace/pretrain_vla/v3/data_factory/v33_sft_train.jsonl")
OUT_MID = V4_DIR / "v4_midtrain.jsonl"
OUT_SFT = V4_DIR / "v4_sft_train.jsonl"


def extract_text_from_row(r: dict) -> str:
    # Clean game-script narrative extraction (avoids old <thought> tag clash!)
    if isinstance(r.get("sections"), dict) and isinstance(r.get("output_sections"), dict):
        sec = r["sections"]
        osec = r["output_sections"]
        say = (osec.get("say") or "").strip()
        if len(say) >= 12:
            parts = []
            if sec.get("persona"):
                parts.append(f"【角色】{sec['persona']}")
            if sec.get("state"):
                parts.append(f"【情境】{sec['state']}")
            if sec.get("history"):
                parts.append(f"【前情】{sec['history']}")
            if sec.get("input"):
                parts.append(f"玩家：{sec['input']}")
            parts.append(f"NPC：{say}")
            return "\n".join(parts)
    if isinstance(r.get("text"), str) and len(r["text"].strip()) > 40:
        return r["text"].strip()
    if isinstance(r.get("messages"), list):
        parts = []
        for m in r["messages"]:
            role = m.get("role", "")
            content = (m.get("content") or "").strip()
            if content:
                parts.append(f"{role}: {content}")
        return "\n".join(parts)
    if isinstance(r.get("conversations"), list):
        parts = []
        for m in r["conversations"]:
            role = m.get("from", m.get("role", ""))
            content = (m.get("value") or m.get("content") or "").strip()
            if content:
                parts.append(f"{role}: {content}")
        return "\n".join(parts)
    if isinstance(r.get("prompt"), str) and isinstance(r.get("response"), str):
        return r["prompt"].strip() + "\n" + r["response"].strip()
    return ""


def build_midtrain(rng: random.Random):
    docs = []
    # 1. Local Chinese game NPC & narrative prose files
    sources = [
        "/workspace/pretrain_vla/data/data_zh_game/localized_game_npc.jsonl",
        "/workspace/pretrain_vla/data/data_zh_game/qwen4_audited_game_npc.jsonl",
        "/workspace/pretrain_vla/data/data_zh_game/qwen4_synth_multi.jsonl",
        "/workspace/pretrain_vla/data/data_zh_game/qwen4_iter4_multi34.jsonl",
        "/workspace/pretrain_vla/data/data_zh_v4_5_anneal/train.jsonl",
        "/workspace/pretrain_vla/v3/data_factory/prose_block_bank.jsonl",
    ]
    for sp in sources:
        p = Path(sp)
        if not p.exists():
            continue
        cnt = 0
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            txt = extract_text_from_row(r)
            if len(txt) >= 80:
                docs.append(txt)
                cnt += 1
        print(f"  [Midtrain src] {p.name}: {cnt} docs", flush=True)

    # 2. Local HuggingFace roleplay parquet/jsonl caches if present
    hf_globs = [
        "/workspace/.cache/huggingface/hub/datasets--Johnson8187--role-play-chinese/snapshots/*/*",
        "/workspace/.cache/huggingface/hub/datasets--LooksJuicy--Chinese-Roleplay-SingleTurn/snapshots/*/*",
        "/workspace/.cache/huggingface/hub/datasets--Neph0s--CoSER/snapshots/*/*",
        "/workspace/.cache/huggingface/hub/datasets--cow9000--aicivs-npc-distillation/snapshots/*/*",
    ]
    try:
        import pyarrow.parquet as pq
        has_pq = True
    except Exception:
        has_pq = False

    for g in hf_globs:
        for fp in glob.glob(g):
            if fp.endswith(".jsonl") or fp.endswith(".json"):
                cnt = 0
                try:
                    for l in open(fp, encoding="utf-8"):
                        if not l.strip():
                            continue
                        r = json.loads(l)
                        txt = extract_text_from_row(r)
                        if len(txt) >= 80:
                            docs.append(txt)
                            cnt += 1
                            if cnt >= 15000:
                                break
                    if cnt:
                        print(f"  [Midtrain HF jsonl] {Path(fp).name}: {cnt} docs", flush=True)
                except Exception:
                    pass
            elif fp.endswith(".parquet") and has_pq:
                cnt = 0
                try:
                    tbl = pq.read_table(fp)
                    for row in tbl.to_pylist()[:15000]:
                        txt = extract_text_from_row(row)
                        if len(txt) >= 80:
                            docs.append(txt)
                            cnt += 1
                    if cnt:
                        print(f"  [Midtrain HF parquet] {Path(fp).name}: {cnt} docs", flush=True)
                except Exception:
                    pass

    rng.shuffle(docs)
    # Cap around ~40,000 high-density docs (~20-35M tokens, ~10-12 min on H100!)
    docs = list(dict.fromkeys(docs))
    rng.shuffle(docs)
    docs = docs[:40000]
    total_chars = sum(len(d) for d in docs)
    with open(OUT_MID, "w", encoding="utf-8") as fout:
        for d in docs:
            fout.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
    print(f"[Midtrain DONE] {len(docs)} docs ({total_chars/1e6:.1f}M chars) -> {OUT_MID}", flush=True)


def build_clean_sft(rng: random.Random):
    rows = [json.loads(l) for l in open(V33_TRAIN, encoding="utf-8") if l.strip()]
    rng.shuffle(rows)

    cliche_caps = {
        "你倒是会挑时候": 25,
        "丑话说前头": 120,
        "不过话说回来": 120,
    }
    cliche_seen = {k: 0 for k in cliche_caps}

    kept = []
    dropped = {k: 0 for k in cliche_caps}
    for r in rows:
        resp = r["response"]
        drop = False
        for k, cap in cliche_caps.items():
            if k in resp:
                if cliche_seen[k] >= cap:
                    drop = True
                    dropped[k] += 1
                    break
        if drop:
            continue
        for k in cliche_caps:
            if k in resp:
                cliche_seen[k] += 1
        kept.append(r)

    with open(OUT_SFT, "w", encoding="utf-8") as fout:
        for r in kept:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Anti-Cliché SFT DONE] kept={len(kept)}/{len(rows)} | dropped={dropped} -> {OUT_SFT}", flush=True)


def main():
    rng = random.Random(202604)
    build_midtrain(rng)
    build_clean_sft(rng)


if __name__ == "__main__":
    main()
