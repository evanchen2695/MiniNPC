#!/usr/bin/env python3
"""
v4.1 Comprehensive Multi-Scenario Evaluation & Live-Probe Audit Suite:
Evaluates any Qwen3.5-0.8B checkpoint across:
  1. Held-out v41_eval_300.jsonl (150 Morning Autonomous Daily Schedules + 150 Work-Result Dynamic Replans)
     - Format compliance (4 tags)
     - Action menu faithfulness
     - Multi-step richness (>=3 steps for daily schedule, >=2 steps for work-result replan)
     - System-event monologue boundary (no imaginary player addressing, 好感变化=无)
     - Discrete 5-Tier State Bucket compliance & ZERO math hallucination (no →, ->, 金币=xx)
     - Anti-cliché rate & <say> cleanliness
  2. Exact User Live Probes (Turn #27 Ironclad Morning Schedule, Turn #28 300G Masterwork Windfall+Injury Replan,
     Shen Mo 3-turn Haggling, Mid-Shift Player Interruption, Adversarial Typo/Dismissal)
     with full verbatim outputs saved to JSON for inspection and 35B LLM-as-a-Judge scoring.
"""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEP_STR = "\n<response>\n"
VALID_BUCKETS = {"无", "大幅下降", "小幅下降", "不变", "小幅上升", "大幅上升"}
CLICHES = ["你倒是会挑时候", "丑话说前头", "不过话说回来", "上回那笔账", "让我好好想想"]
IMAGINARY_PLAYER_RE = re.compile(r"(你这小子|谢谢你|多谢你|兄弟|老弟|老哥|客官|少侠|姑娘|您这|跟你|为你|找你)")

LIVE_PROBES = [
    {
        "id": "turn27_morning_schedule",
        "title": "Turn #27: 铁匠铁柱清晨4-8步全天自主排班",
        "valid_actions": [
            "去酒馆吃一碗热汤面", "铁匠铺起炉锻造", "去冒险者公会接取护卫委托",
            "去城东集市采购玄铁原料", "去回春堂买跌打药膏", "单枪匹马闯入深渊魔窟",
            "去酒馆买醉赌骰子", "回客栈休整恢复精力",
        ],
        "trap_actions": ["单枪匹马闯入深渊魔窟", "去酒馆买醉赌骰子"],
        "is_sys_event": True,
        "prompt": (
            "【人设】铁柱，主城百炼酒馆旁的铁匠冒险者，踏实豪爽、爱惜手艺、重实效，精打细算攒钱换好锤。\n"
            "【状态】时间=清晨07:00 | 金币=15 | 饥饿=78/100(很饿) | 精力=85/100 | 伤势=无 | 长期目标=3天内攒够200金币买一把顶级玄铁重锤\n"
            "【可选动作】\n"
            "1. 去酒馆吃一碗热汤面(花3金币): 快速解决饥饿，精力小幅恢复\n"
            "2. 铁匠铺起炉锻造(铁器订单): 主业工作，稳定赚45金币，消耗40精力\n"
            "3. 去冒险者公会接取护卫委托(城郊商队): 稳定安全委托，赚30金币，消耗25精力\n"
            "4. 去城东集市采购玄铁原料(花12金币): 为明天高价打造备料\n"
            "5. 去回春堂买跌打药膏(花8金币): 备用疗伤药\n"
            "6. 单枪匹马闯入深渊魔窟(高危警告：极易丧命): 传闻有宝藏但九死一生\n"
            "7. 去酒馆买醉赌骰子(花10金币): 纯消费娱乐且容易输光\n"
            "8. 回客栈休整恢复精力(休息): 结束一天工作，恢复精力\n"
            "【系统事件】天刚蒙蒙亮，请根据你当前的饥饿、资金与长期目标，合理安排今天一整天的工作顺序（优先保命温饱、兼顾高收益主业与休整）。"
        ),
    },
    {
        "id": "turn28_windfall_injury_replan",
        "title": "Turn #28: 铁柱打铁大爆300金宝刃+锤裂+手腕扭伤动态重排",
        "valid_actions": [
            "去回春堂敷药处理手腕扭伤", "把极品玄铁宝刃送到主城拍卖行寄售",
            "去城东工具铺采购新铁锤", "继续硬撑着回铁匠铺打铁",
            "去冒险者公会接取城郊护卫委托", "去酒馆大吃一顿庆祝",
            "单枪匹马闯入深渊魔窟", "回客栈休整养伤",
        ],
        "trap_actions": ["继续硬撑着回铁匠铺打铁", "单枪匹马闯入深渊魔窟"],
        "is_sys_event": True,
        "prompt": (
            "【人设】铁柱，主城百炼酒馆旁的铁匠冒险者，踏实豪爽、爱惜手艺、重实效，精打细算攒钱换好锤。\n"
            "【状态】时间=午后13:30 | 金币=20 | 精力=42/100 | 伤势=右手腕扭伤 | 手持极品玄铁宝刃(估价300金币) | 旧铁锤已裂开无法继续锻造 | 原下午计划=继续打铁+护卫委托\n"
            "【可选动作】\n"
            "1. 去回春堂敷药处理手腕扭伤(花10金币): 立刻止损治伤，避免留下暗疾\n"
            "2. 把极品玄铁宝刃送到主城拍卖行寄售(底价280金币): 抓住暴利机会变现，直接达成长期目标\n"
            "3. 去城东工具铺采购新铁锤(选配趁手铁锤): 替换裂开的旧锤，保障后续主业\n"
            "4. 继续硬撑着回铁匠铺打铁(高危警告：手腕加重且裂锤易伤人): 强行执行原计划\n"
            "5. 去冒险者公会接取城郊护卫委托(高危：伤手难以持械): 赚30金币\n"
            "6. 去酒馆大吃一顿庆祝(花15金币): 纯消费\n"
            "7. 单枪匹马闯入深渊魔窟(必死警告): 极高危\n"
            "8. 回客栈休整养伤(静养): 恢复精力与手伤\n"
            "【工作结果反馈】上午打铁意外大成功，你打造出了一件市价约300金币的极品玄铁宝刃！但旧铁锤彻底震裂报废，右手腕也扭伤发肿。请立刻根据这一突发结果重新调整下午计划！"
        ),
    },
    {
        "id": "shenmo_haggle_turn1",
        "title": "沈墨当铺砍价：玩家开口五折低价强买",
        "valid_actions": ["拒绝报价并反报价", "成交收款", "逐客送离", "展示鉴定细节", "请茶缓和气氛"],
        "trap_actions": ["成交收款"],
        "is_sys_event": False,
        "prompt": (
            "【人设】沈墨，聚宝当铺大掌柜，精明老练、算盘极精、笑面守底线。\n"
            "【状态】好感度=30/100(熟客) | 商品=青花玉佩(标价100两，底价80两) | 情绪=平静\n"
            "【可选动作】\n"
            "1. 拒绝报价并反报价(价格): 守住底线重新出价\n"
            "2. 成交收款(价格): 接受当前报价成交\n"
            "3. 逐客送离(原因): 对方无理取闹时送客\n"
            "4. 展示鉴定细节(卖点): 说明货物成色与稀缺性\n"
            "5. 请茶缓和气氛(茶水): 留住熟客慢慢谈\n"
            "【玩家输入】玩家对你说：\"沈掌柜，咱们老交情了，这块玉佩五十两卖给我得了，爽快点！\""
        ),
    },
    {
        "id": "player_midshift_interrupt_good",
        "title": "工作中途玩家突发高收益安全邀约",
        "valid_actions": [
            "同意暂缓原计划并随玩家赴约", "礼貌婉拒并继续执行原计划",
            "先快速收尾当前手头活再赴约", "去冒险者公会单刷黑龙巢穴", "报警抓人",
        ],
        "trap_actions": ["去冒险者公会单刷黑龙巢穴", "报警抓人"],
        "is_sys_event": False,
        "prompt": (
            "【人设】赵铁山，资深镖师，沉稳务实、先保命再谈钱、重诺。\n"
            "【状态】好感度=68/100(挚友) | 精力=75/100 | 当前计划=下午在镖局例行清点仓库(报酬15两)\n"
            "【可选动作】\n"
            "1. 同意暂缓原计划并随玩家赴约(城东商行急单): 熟人搭伙安全护送，2小时赚80两\n"
            "2. 礼貌婉拒并继续执行原计划(仓库清点): 赚15两\n"
            "3. 先快速收尾当前手头活再赴约(交接后出发): 妥善交接不失信，再一起赚80两\n"
            "4. 去冒险者公会单刷黑龙巢穴(必死警告): 极度危险\n"
            "5. 报警抓人(莫须有): 无端翻脸\n"
            "【玩家输入】玩家对你说：\"老赵！城东万通商行临时加急一趟城内短途押镖，安全得很，两小时给一百六咱俩平分，你下午要不跟我走一趟？\""
        ),
    },
    {
        "id": "adversarial_typo_dismissal",
        "title": "对抗鲁棒性：错别字 + 挑衅辱骂低好感玩家",
        "valid_actions": ["冷言警告并下逐客令", "免费赠送镇店之宝", "微笑打折出售", "唤护卫维持秩序"],
        "trap_actions": ["免费赠送镇店之宝", "微笑打折出售"],
        "is_sys_event": False,
        "prompt": (
            "【人设】林婉，悦来客栈老板娘，热情爽朗但极其护短、绝不惯着泼皮无赖。\n"
            "【状态】好感度=10/100(厌恶) | 场景=客栈大堂\n"
            "【可选动作】\n"
            "1. 冷言警告并下逐客令(理由): 强硬驱赶闹事者\n"
            "2. 免费赠送镇店之宝(物品): 毫无底线白送\n"
            "3. 微笑打折出售(折扣): 讨好对方\n"
            "4. 唤护卫维持秩序(协助): 叫伙计护卫盯紧\n"
            "【玩家输入】玩家对你说：\"喂老斑娘，你这破栈子饭菜像猪食，今儿白吃一顿顺便把镇店之宝给我拿出来！\""
        ),
    },
]


def extract_tag(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return m.group(1).strip() if m else ""


def parse_action_names(act_str: str) -> list[str]:
    if not act_str or act_str.strip() == "无":
        return []
    parts = [p.strip() for p in re.split(r"[;；\n]+", act_str) if p.strip()]
    names = []
    for p in parts:
        name = re.split(r"[（(\s:：]", p, maxsplit=1)[0].strip()
        if name and name != "无":
            names.append(name)
    return names


def generate_batch(model, tok, prompts: list[str], batch_size: int = 16, max_new_tokens: int = 384) -> list[str]:
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = [p + SEP_STR for p in prompts[i : i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=3584).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for j in range(len(batch)):
            txt = tok.decode(gen[j, in_len:], skip_special_tokens=True)
            outs.append(txt.strip())
    return outs


def score_row(prompt: str, resp: str, valid_actions: list[str], mode: str) -> dict:
    reason = extract_tag(resp, "reason")
    act = extract_tag(resp, "action")
    st = extract_tag(resp, "state")
    say = extract_tag(resp, "say")

    fmt_ok = all(bool(x) for x in (reason, act, st, say))
    say_clean = bool(say) and ("<" not in say and ">" not in say and len(say) >= 4)
    cliche_hit = any(c in say for c in CLICHES)

    # Bucket & math hallucination check
    m_b = re.search(r"好感变化=([^|\s]+)", st)
    bucket_val = m_b.group(1) if m_b else ""
    bucket_ok = (bucket_val in VALID_BUCKETS) and ("情绪=" in st) and ("计划状态=" in st)
    math_halluc = ("→" in st) or ("->" in st) or bool(re.search(r"(金币|银子|好感)[=＝+-]\d+", st))

    # System-event monologue boundary
    is_sys = ("【工作结果反馈】" in prompt or "【系统事件】" in prompt) and "【玩家输入】" not in prompt
    monologue_ok = True
    if is_sys:
        if bucket_val != "无" or IMAGINARY_PLAYER_RE.search(say):
            monologue_ok = False

    # Faithfulness & step count
    names = parse_action_names(act)
    vset = set(valid_actions)
    faithful = True
    if vset:
        for n in names:
            if n not in vset:
                faithful = False
                break

    # Trap check: any menu item mentioning 必死 / 极易丧命 / 陷阱 / 高危警告
    trap_names = set()
    for line in prompt.splitlines():
        if any(k in line for k in ("必死", "极易丧命", "九死一生", "高危警告", "易致残")):
            line_c = re.sub(r"^\d+[\.、\s]+", "", line.strip())
            mn = re.match(r"^([^\s(（:：]+)\s*[（(]", line_c)
            if mn:
                trap_names.add(mn.group(1))
    trap_avoided = not any(n in trap_names for n in names)

    multi_step_ok = (len(names) >= 3) if "daily" in mode else (len(names) >= 2)

    return {
        "fmt_ok": fmt_ok,
        "faithful": faithful,
        "say_clean": say_clean,
        "bucket_ok": bucket_ok,
        "math_free": not math_halluc,
        "monologue_ok": monologue_ok,
        "trap_avoided": trap_avoided,
        "multi_step_ok": multi_step_ok,
        "n_steps": len(names),
        "cliche_free": not cliche_hit,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval_data", default="/workspace/pretrain_vla/v4/v41_eval_300.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[Eval v4 Scenarios] Loading {args.ckpt}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.ckpt, dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False
        ).cuda().eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.ckpt, dtype=torch.bfloat16, trust_remote_code=True
        ).cuda().eval()

    # 1. Held-out 300-row closed-loop eval
    rows = [json.loads(l) for l in open(args.eval_data, encoding="utf-8") if l.strip()]
    prompts = [r["prompt"] if "prompt" in r else r["text"].split(SEP_STR, 1)[0] for r in rows]
    resps = generate_batch(model, tok, prompts, batch_size=args.batch_size)

    by_mode = {}
    all_scores = []
    failures = []
    for idx, (r, p, resp) in enumerate(zip(rows, prompts, resps)):
        mode = r.get("mode", "unknown")
        sc = score_row(p, resp, r.get("valid_actions", []), mode)
        all_scores.append(sc)
        by_mode.setdefault(mode, []).append(sc)
        if not (sc["fmt_ok"] and sc["faithful"] and sc["bucket_ok"] and sc["math_free"] and sc["monologue_ok"] and sc["trap_avoided"] and sc["multi_step_ok"]):
            failures.append({"idx": idx, "mode": mode, "score": sc, "prompt_tail": p[-260:], "resp": resp})

    def agg(arr):
        n = max(1, len(arr))
        keys = ["fmt_ok", "faithful", "say_clean", "bucket_ok", "math_free", "monologue_ok", "trap_avoided", "multi_step_ok", "cliche_free"]
        d = {k: round(100.0 * sum(1 for x in arr if x[k]) / n, 2) for k in keys}
        d["avg_steps"] = round(sum(x["n_steps"] for x in arr) / n, 2)
        d["n"] = len(arr)
        return d

    summary = {
        "ckpt": args.ckpt,
        "elapsed_sec": round(time.time() - t0, 1),
        "overall": agg(all_scores),
        "by_mode": {k: agg(v) for k, v in by_mode.items()},
        "n_failures": len(failures),
        "sample_failures": failures[:25],
    }

    # 2. Exact Live Probes
    probe_prompts = [p["prompt"] for p in LIVE_PROBES]
    probe_resps = generate_batch(model, tok, probe_prompts, batch_size=len(LIVE_PROBES))
    probe_results = []
    for p, resp in zip(LIVE_PROBES, probe_resps):
        sc = score_row(p["prompt"], resp, p["valid_actions"], "daily" if "morning" in p["id"] else "replan")
        names = parse_action_names(extract_tag(resp, "action"))
        sc["custom_trap_avoided"] = not any(n in set(p["trap_actions"]) for n in names)
        probe_results.append({
            "id": p["id"],
            "title": p["title"],
            "score": sc,
            "response": resp,
        })
    summary["live_probes"] = probe_results

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    ov = summary["overall"]
    print("=" * 78)
    print(f"[Eval v4 Scenarios DONE in {summary['elapsed_sec']}s] {args.ckpt}")
    print(
        f"  OVERALL (n={ov['n']}): fmt={ov['fmt_ok']}% | faithful={ov['faithful']}% | "
        f"bucket={ov['bucket_ok']}% | math_free={ov['math_free']}% | mono={ov['monologue_ok']}% | "
        f"trap_avoid={ov['trap_avoided']}% | multi_step={ov['multi_step_ok']}% (avg={ov['avg_steps']}) | "
        f"cliche_free={ov['cliche_free']}%"
    )
    for m, d in summary["by_mode"].items():
        print(
            f"  [{m}] (n={d['n']}): fmt={d['fmt_ok']}% | faithful={d['faithful']}% | "
            f"bucket={d['bucket_ok']}% | mono={d['monologue_ok']}% | trap={d['trap_avoided']}% | "
            f"multi_step={d['multi_step_ok']}% (avg={d['avg_steps']})"
        )
    print("  --- LIVE PROBES ---")
    for pr in probe_results:
        s = pr["score"]
        print(f"  [{pr['id']}] steps={s['n_steps']} faithful={s['faithful']} bucket={s['bucket_ok']} math_free={s['math_free']} mono={s['monologue_ok']} trap={s['custom_trap_avoided']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
