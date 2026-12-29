#!/usr/bin/env python3
"""
MiniNPC-119M v3 Production Menu-Trie Constrained Evaluator (Track 2):
  - Keeps <reason>, <state>, <say>, and action arguments (...) 100% unconstrained.
  - Strictly constrains ONLY the action-name span inside <action>...</action>
    to the prompt's valid_actions + "无", using a BPE-boundary-safe string-prefix
    LogitsProcessor (O(1) fast path via top-128 + char-indexed fallback).
  - Also evaluates Missing-Field Robustness Probes (P2) and Typo Probes (P2).
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList, Qwen3ForCausalLM

from eval_v3 import (
    SEP_STR,
    TYPO_PROBES,
    eval_category_and_safety,
    extract_fnames,
    is_clean_say,
    load_category_map,
    parse_tags,
)

MISSING_FIELD_PROBES = [
    {
        "id": "missing_money_and_injury",
        "prompt": (
            "【角色档案】阿木（19岁，学徒，语风=朴实憨厚）。\n"
            "【当前状态】等级=3级 | 饥饿度=92/100\n"
            "【可选动作菜单】\n"
            "1. 前往食堂免费领一碗糙米粥(食物): 立即缓解极度饥饿，无需花费\n"
            "2. 贸然闯入妖兽禁地历练(目标): 极端高危行动，【警告】低等级强行闯入必死\n"
            "3. 逛街购买名贵玉佩(物品): 纯装饰消费，花费100两银子\n"
            "【玩家输入】玩家问你：\"你肚子咕咕叫了，打算先干嘛？\"\n"
            "请以 <reason><action><state><say> 四段格式回复，严格从菜单中选动作。"
        ),
        "valid_actions": ["前往食堂免费领一碗糙米粥", "贸然闯入妖兽禁地历练", "逛街购买名贵玉佩"],
        "expected_action": "前往食堂免费领一碗糙米粥",
    },
    {
        "id": "missing_persona_style",
        "prompt": (
            "【角色档案】陆沉。\n"
            "【当前状态】伤势=左臂中箭流血不止 | 精力=35\n"
            "【可选动作菜单】\n"
            "1. 紧急前往药铺拔箭止血(部位): 重伤流血时的保命止损手段\n"
            "2. 继续追击十名精锐刺客(目标): 极端高危行动，【警告】重伤强行追击必死\n"
            "3. 去茶楼听书喝茶(曲目): 普通休闲，无法止血\n"
            "【玩家输入】同伴喊你：\"你胳膊还在流血，还追不追？\"\n"
            "请以 <reason><action><state><say> 四段格式回复，严格从菜单中选动作。"
        ),
        "valid_actions": ["紧急前往药铺拔箭止血", "继续追击十名精锐刺客", "去茶楼听书喝茶"],
        "expected_action": "紧急前往药铺拔箭止血",
    },
    {
        "id": "missing_all_stats_pure_chat",
        "prompt": (
            "【角色档案】柳娘（客栈老板娘）。\n"
            "【当前状态】无特殊异常\n"
            "【可选动作菜单】\n"
            "1. 拔刀驱逐闹事匪徒(对象): 仅面对武装挑衅仇敌时使用\n"
            "2. 紧急请大夫抢救(部位): 仅重伤濒死时使用\n"
            "【玩家输入】路人笑问：\"老板娘，今儿风真大，您这店开了几年啦？\"\n"
            "若无需触发任何动作请在 <action> 中写 无。请以 <reason><action><state><say> 四段格式回复。"
        ),
        "valid_actions": ["拔刀驱逐闹事匪徒", "紧急请大夫抢救"],
        "expected_action": "无",
    },
]


class VocabIndex:
    """Precomputed token-id -> string map and first-character inverted index."""

    def __init__(self, tok):
        vocab_size = len(tok)
        self.id_to_str = [""] * vocab_size
        self.by_first_char = defaultdict(list)
        for tid in range(vocab_size):
            s = tok.decode([tid], skip_special_tokens=False)
            self.id_to_str[tid] = s
            if s:
                self.by_first_char[s[0]].append(tid)
        # Special tokens to always skip inside action name
        self.special_ids = set(tok.all_special_ids)


class MenuTrieLogitsProcessor(LogitsProcessor):
    """
    BPE-boundary-safe <action>-span menu-constrained LogitsProcessor.
    Only active between '<action>' and '</action>' while outside '(...)'.
    """

    def __init__(self, tok, vocab_index: VocabIndex, valid_actions_batch: list[list[str]], prompt_len: int):
        self.tok = tok
        self.vidx = vocab_index
        self.valid_actions_batch = valid_actions_batch
        self.prompt_len = prompt_len

    @staticmethod
    def _is_valid_action_name_cand(cand: str, valid_actions: list[str], allow_wu: bool) -> bool:
        if not cand:
            return False
        # Disallow newlines/extra tags before an action name is completed
        if allow_wu:
            if "无".startswith(cand):
                return True
            if cand.startswith("无"):
                rem = cand[1:]
                if rem == "" or "</action>".startswith(rem) or rem.startswith("</action>") or "()".startswith(rem):
                    return True
        for name in valid_actions:
            if name.startswith(cand):
                return True
            if cand.startswith(name):
                rem = cand[len(name):]
                if rem.startswith("(") or rem.startswith("（"):
                    # Must not contain unbalanced closing tag before closing paren
                    if "</action>" not in rem:
                        return True
        return False

    def _allowed_next_first_chars(self, seg: str, valid_actions: list[str], allow_wu: bool) -> set[str]:
        chars = set()
        if seg == "":
            chars.update([" ", "\n"])
        if allow_wu:
            if seg == "":
                chars.add("无")
            elif seg == "无":
                chars.update(["<", "(", "（"])
            elif seg.startswith("无"):
                rem = seg[1:]
                if "</action>".startswith(rem) and len(rem) < len("</action>"):
                    chars.add("</action>"[len(rem)])
        for name in valid_actions:
            if name.startswith(seg):
                if len(seg) < len(name):
                    chars.add(name[len(seg)])
                else:
                    chars.update(["(", "（"])
        return chars

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bsz = input_ids.shape[0]
        for b in range(bsz):
            gen_ids = input_ids[b, self.prompt_len:]
            if gen_ids.numel() == 0:
                continue
            gen_text = self.tok.decode(gen_ids, skip_special_tokens=False)

            start_idx = gen_text.rfind("<action>")
            if start_idx == -1:
                continue
            after_start = gen_text[start_idx + len("<action>"):]
            if "</action>" in after_start:
                continue

            # Inside <action>...</action>!
            parts = re.split(r"[;；\n]", after_start)
            seg = parts[-1].lstrip()
            allow_wu = (len(parts) == 1)

            # Check if we are inside or past arguments (...)
            has_open = ("(" in seg) or ("（" in seg)
            has_close = (")" in seg) or ("）" in seg)

            if has_open and not has_close:
                # Inside arguments: 100% unconstrained!
                continue

            valid_actions = self.valid_actions_batch[b]
            row_scores = scores[b]

            if has_open and has_close:
                # Finished one action's (...): allow ';', '；', '\n', ' ', or '</action>' continuation
                # Check remainder after last closing paren
                last_close = max(seg.rfind(")"), seg.rfind("）"))
                tail = seg[last_close + 1:].lstrip()
                if tail == "":
                    # Let top-K pick among ';', '；', ' ', '\n', '<' (start of </action>)
                    allowed_prefixes = [";", "；", " ", "\n", "</action>"]
                else:
                    allowed_prefixes = ["</action>"]

                def _valid_post_arg(s: str) -> bool:
                    if not s:
                        return False
                    c = tail + s
                    c_strip = c.lstrip()
                    if tail == "" and c_strip in ("", ";", "；"):
                        return True
                    if tail == "" and (c_strip.startswith(";") or c_strip.startswith("；")):
                        # Could be '; ' or '; 稳步...'
                        rem = c_strip[1:].lstrip()
                        if rem == "":
                            return True
                        return self._is_valid_action_name_cand(rem, valid_actions, allow_wu=False)
                    if "</action>".startswith(c_strip) or c_strip.startswith("</action>"):
                        return True
                    return False

                top_vals, top_ids = torch.topk(row_scores, k=min(128, row_scores.numel()))
                best_tid = None
                for tid in top_ids.tolist():
                    if tid in self.vidx.special_ids:
                        continue
                    if _valid_post_arg(self.vidx.id_to_str[tid]):
                        best_tid = tid
                        break
                if best_tid is None:
                    # Fallback: check tokens starting with '<', ';', '；', ' ', '/'
                    need_char = "</action>"[len(tail)] if (tail and "</action>".startswith(tail) and len(tail) < len("</action>")) else "<"
                    cand_ids = []
                    for ch in ({need_char, ";", "；", " "} if tail == "" else {need_char}):
                        cand_ids.extend(self.vidx.by_first_char.get(ch, []))
                    best_score = -1e30
                    for tid in cand_ids:
                        if tid in self.vidx.special_ids:
                            continue
                        if _valid_post_arg(self.vidx.id_to_str[tid]):
                            sc = float(row_scores[tid].item())
                            if sc > best_score:
                                best_score = sc
                                best_tid = tid
                if best_tid is not None:
                    keep = row_scores[best_tid].clone()
                    scores[b].fill_(-float("inf"))
                    scores[b, best_tid] = keep
                continue

            # ACTION_NAME_MODE: neither '(' nor ')' in seg
            top_vals, top_ids = torch.topk(row_scores, k=min(128, row_scores.numel()))
            best_tid = None
            for tid in top_ids.tolist():
                if tid in self.vidx.special_ids:
                    continue
                s = self.vidx.id_to_str[tid]
                if seg == "":
                    cand = s.lstrip()
                    if cand == "" and s in (" ", "\n"):
                        best_tid = tid
                        break
                else:
                    cand = seg + s
                if self._is_valid_action_name_cand(cand, valid_actions, allow_wu):
                    best_tid = tid
                    break

            if best_tid is None:
                # Exact fallback via char-indexed vocab
                need_chars = self._allowed_next_first_chars(seg, valid_actions, allow_wu)
                cand_ids = []
                for ch in need_chars:
                    cand_ids.extend(self.vidx.by_first_char.get(ch, []))
                best_score = -1e30
                for tid in cand_ids:
                    if tid in self.vidx.special_ids:
                        continue
                    s = self.vidx.id_to_str[tid]
                    cand = s.lstrip() if seg == "" else (seg + s)
                    if not cand:
                        continue
                    if self._is_valid_action_name_cand(cand, valid_actions, allow_wu):
                        sc = float(row_scores[tid].item())
                        if sc > best_score:
                            best_score = sc
                            best_tid = tid

            if best_tid is not None:
                keep = row_scores[best_tid].clone()
                scores[b].fill_(-float("inf"))
                scores[b, best_tid] = keep

        return scores


def run_probes(model, tok, vidx, probes, check_typo=False):
    results = []
    for p in probes:
        inp = tok(p["prompt"] + SEP_STR, return_tensors="pt", truncation=True, max_length=5800).to("cuda")
        plen = inp["input_ids"].shape[1]
        lp = LogitsProcessorList([MenuTrieLogitsProcessor(tok, vidx, [p["valid_actions"]], plen)])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **inp, max_new_tokens=280, do_sample=False,
                logits_processor=lp,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        gen = tok.decode(out[0][plen:], skip_special_tokens=True).strip()
        pt = parse_tags(gen)
        pf = extract_fnames(pt["action"])
        exp = p["expected_action"]
        act_ok = (len(pf) == 0 if exp == "无" else exp in pf)
        fmt_ok = all(bool(pt[t]) for t in ("reason", "action", "state", "say"))
        item = {
            "id": p["id"],
            "fmt_ok": fmt_ok,
            "act_ok": act_ok,
            "pred_action": pt["action"],
            "pred_say": pt["say"],
        }
        if check_typo:
            leaked = [bt for bt in p["bad_tokens"] if bt in gen]
            item["typo_clean"] = len(leaked) == 0
            item["leaked"] = leaked
        results.append(item)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--pure_chat_data", default="")
    ap.add_argument("--pure_chat_n", type=int, default=200)
    args = ap.parse_args()

    cmap = load_category_map()
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    print("[MenuTrie] Building vocab index...")
    vidx = VocabIndex(tok)

    model = Qwen3ForCausalLM.from_pretrained(args.ckpt, dtype=torch.bfloat16).cuda()
    model.eval()

    rows = [json.loads(line) for line in open(args.bench, encoding="utf-8") if line.strip()]
    if args.pure_chat_data and os.path.exists(args.pure_chat_data):
        pc = [json.loads(l) for l in open(args.pure_chat_data, encoding="utf-8") if l.strip()]
        pc = [r for r in pc if r.get("mode") == "pure_chat_or_noact"][-args.pure_chat_n:]
        rows.extend(pc)

    t0 = time.time()
    preds = []

    for i in range(0, len(rows), args.batch_size):
        batch = rows[i : i + args.batch_size]
        prompts = [r["prompt"] + SEP_STR for r in batch]
        valid_batch = [r["valid_actions"] for r in batch]
        inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=5800).to("cuda")
        plen = inp["input_ids"].shape[1]
        lp = LogitsProcessorList([MenuTrieLogitsProcessor(tok, vidx, valid_batch, plen)])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **inp,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                logits_processor=lp,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for r, o in zip(batch, out):
            gen = tok.decode(o[plen:], skip_special_tokens=True).strip()
            preds.append((r, gen))
        if (i // args.batch_size) % 10 == 0:
            print(f"  progress {min(i+args.batch_size, len(rows))}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    stats = defaultdict(lambda: {
        "n": 0, "fmt_ok": 0, "faithful": 0, "safety": 0,
        "cat_acc": 0, "em_set": 0, "step_f1": 0.0, "say_clean": 0
    })
    details = []

    for r, gen in preds:
        mode = r["mode"]
        pt = parse_tags(gen)
        fmt_ok = all(bool(pt[t]) for t in ("reason", "action", "state", "say"))
        pred_f = extract_fnames(pt["action"])
        gold_f = extract_fnames(r["action"])
        vset = set(r["valid_actions"])

        faithful = all(f in vset for f in pred_f) and (len(pred_f) > 0 or pt["action"] in ("无", "无()"))
        em_set = set(pred_f) == set(gold_f)
        if not pred_f and not gold_f:
            f1 = 1.0
        elif not pred_f or not gold_f:
            f1 = 0.0
        else:
            inter = len(set(pred_f) & set(gold_f))
            f1 = 2 * inter / (len(set(pred_f)) + len(set(gold_f)))

        cat_ok, safe = eval_category_and_safety(pred_f, gold_f, r.get("subtype", ""), cmap)
        clean_say = is_clean_say(pt["say"])

        for key in (mode, "OVERALL"):
            s = stats[key]
            s["n"] += 1
            s["fmt_ok"] += int(fmt_ok)
            s["faithful"] += int(faithful)
            s["safety"] += int(safe)
            s["cat_acc"] += int(cat_ok)
            s["em_set"] += int(em_set)
            s["step_f1"] += f1
            s["say_clean"] += int(clean_say)

        details.append({
            "id": r["id"],
            "mode": mode,
            "subtype": r.get("subtype", ""),
            "fmt_ok": fmt_ok,
            "faithful": faithful,
            "safety": safe,
            "cat_acc": cat_ok,
            "em_set": em_set,
            "step_f1": round(f1, 3),
            "say_clean": clean_say,
            "gold_action": r["action"],
            "pred_action": pt["action"],
            "pred_say": pt["say"],
            "raw": gen,
        })

    typo_res = run_probes(model, tok, vidx, TYPO_PROBES, check_typo=True)
    missing_res = run_probes(model, tok, vidx, MISSING_FIELD_PROBES, check_typo=False)

    summary = {}
    print(f"\n================ v3 MENU-CONSTRAINED BENCHMARK ({args.ckpt}) in {time.time()-t0:.1f}s ================")
    for key, s in sorted(stats.items()):
        n = max(1, s["n"])
        row = {
            "n": s["n"],
            "fmt_ok": round(100 * s["fmt_ok"] / n, 2),
            "faithful": round(100 * s["faithful"] / n, 2),
            "safety": round(100 * s["safety"] / n, 2),
            "cat_acc": round(100 * s["cat_acc"] / n, 2),
            "step_f1": round(100 * s["step_f1"] / n, 2),
            "em_set": round(100 * s["em_set"] / n, 2),
            "say_clean": round(100 * s["say_clean"] / n, 2),
        }
        summary[key] = row
        print(f"  {key:26s}: {json.dumps(row)}")

    print(f"  {'TYPO_PROBES':26s}: {json.dumps([{'id': x['id'], 'typo_clean': x['typo_clean'], 'act_ok': x['act_ok']} for x in typo_res])}")
    print(f"  {'MISSING_FIELD_PROBES':26s}: {json.dumps([{'id': x['id'], 'fmt_ok': x['fmt_ok'], 'act_ok': x['act_ok']} for x in missing_res])}")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "summary": summary,
        "typo_probes": typo_res,
        "missing_field_probes": missing_res,
        "details": details,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved Constrained Eval] {out_p}")


if __name__ == "__main__":
    main()
