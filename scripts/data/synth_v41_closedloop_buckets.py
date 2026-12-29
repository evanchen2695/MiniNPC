#!/usr/bin/env python3
"""
v4.1 Closed-Loop Autonomous Daily Scheduling & Work-Result Dynamic Replanning Synthesizer
(Runs on PRO 6000 with Qwen4-35B-A3B-FP8):
  - Pillar A: Morning / Shift Autonomous Multi-Step Work Scheduling (3-6 sequential actions,
    hunger/injury/energy/gold/long-term-goal aware, fatal trap avoidance, pure NPC monologue)
  - Pillar B: Midday Work-Result Feedback -> Dynamic Replanning (windfall jackpot, tool break,
    injury, material shortage, robbery, weather storm, client cancel, player mid-shift interruption)
  - Pillar C: Strict Discrete 5-Tier State Bucket Contract in <state>:
      好感变化=<无|大幅下降|小幅下降|不变|小幅上升|大幅上升> | 情绪=<简短情绪> | 计划状态=<简短推进/重排说明>
    ZERO arithmetic hallucination (no 金币=20->20 or 好感+8->41)!
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from vllm import LLM, SamplingParams

MODEL_PATH = "/workspace/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e"
SEP_STR = "\n<response>\n"

WORLDS = [
    ("奇幻冒险", "主城百炼酒馆/铁匠铺/冒险者公会/主城拍卖行/回春堂/城东集市", "金币"),
    ("武侠江湖", "悦来客栈/聚宝当铺/镇远镖局/回春医馆/演武场/黑市", "两银子"),
    ("仙侠宗门", "外门坊市/炼丹房/灵矿山/藏经阁/试炼谷/宗门执事堂", "灵石"),
    ("市井古代", "铁匠铺/粮行/茶楼/药铺/码头货栈/县衙布告栏", "两银子"),
    ("赛博废土", "义体维修铺/地下黑市/拾荒营地/佣兵酒吧/医疗舱/能源站", "信用点"),
    ("末日避难所", "物资交易站/医疗站/警戒哨塔/工坊/水培农场/废墟外围", "贡献点"),
    ("三国乱世", "军营铁匠棚/郡城茶肆/粮草营/渡口市集/医帐", "五铢钱"),
    ("蒸汽朋克", "飞艇修理厂/齿轮交易所/雾都酒馆/钟表工坊/蒸汽诊所", "金币"),
    ("现代都市", "深夜食堂/二手数码店/修理厂/便利店/侦探事务所/社区医院", "块钱"),
    ("魔法学院", "炼金工坊/魔药铺/图书馆/校医室/任务告示板/决斗场", "魔石"),
]

ROLES = [
    ("铁匠冒险者", "踏实豪爽、爱惜手艺、重实效"),
    ("当铺大掌柜", "精明老练、算盘极精、护短守底线"),
    ("客栈老板娘", "热情爽朗、八面玲珑、持家有道"),
    ("资深镖师", "沉稳务实、先保命再谈钱、重诺"),
    ("炼丹药师", "嘴硬心软、爱惜药材、讲究火候"),
    ("游侠剑客", "干练利落、惜命不莽、警惕性高"),
    ("机甲维修师", "暴躁护短、技术狂、看重工具与配件"),
    ("黑市情报贩", "油滑精明、见利忘义但惜命、消息灵通"),
    ("流浪驯兽师", "随性洒脱、爱宠如命、识货懂行"),
    ("药铺坐堂大夫", "仁心严厉、条理清晰、注重调养"),
    ("雇佣兵团长", "杀伐果断、精打细算、绝不做亏本买卖"),
    ("古董鉴定师", "老辣挑剔、喜怒不形于色、眼力毒辣"),
]

DAILY_GOALS = [
    "3天内攒够200{cur}买一把趁手的顶级工具/主力装备",
    "本周攒够300{cur}还清旧债并扩建铺子",
    "稳步提升等级和基础战力，准备下周的晋升考核",
    "攒够150{cur}囤齐过冬/远行必需的口粮与药剂",
    "修复损坏的主力装备，同时维持每日基本温饱开销",
    "赚取足够口碑与资金，接下城主/商会的长期大单",
]

REPLAN_EVENTS = [
    ("windfall_craft", "正向大爆", "上午干活意外大成功，产出一件市价远超预期的极品稀有货物/装备，但主力工具震裂且你手腕/身体轻微扭伤"),
    ("windfall_bonus", "正向暴利", "刚完成第一单工作，雇主极度满意当场额外打赏双倍酬金，并透露城内某急缺物资正在高价收购"),
    ("tool_broken", "工具损毁", "干活途中核心工具突然彻底断裂，手里没法继续推进剩余原计划，必须先修工具或买替代品"),
    ("injury_midday", "中途受伤", "执行原计划中途遭遇意外导致右臂/右腿重伤流血，继续硬撑剩余高强度工作有致命或致残风险"),
    ("material_shortage", "原料断货", "刚准备开工发现关键原料临时断货涨价三倍，原定盈利方案变成亏本买卖"),
    ("client_cancel", "客户违约", "原定下午的大客户临时取消订单且拒付尾款，导致下午空窗且现金流吃紧"),
    ("robbery_threat", "意外失窃", "午休时发现随身钱袋或部分备料被贼人顺走，原定采购与消费计划全部泡汤"),
    ("weather_storm", "天气突变", "午后突发极端暴雨/沙尘暴，城外一切护卫/采集/赶路任务风险暴增，只能改做室内安全工作"),
    ("fatigue_collapse", "精力透支", "上午连续高强度劳作导致精力暴跌、饥饿难耐，强行执行下午高危任务极易出事故"),
    ("player_interrupt_good", "玩家突发邀约", "你正按原计划准备下午干活时，熟人玩家突然跑来分享一个高收益低风险的限时新机会，问你要不要暂时放下原计划一起去"),
    ("player_interrupt_bad", "玩家高危怂恿", "你正按原计划干活时，陌生/低好感玩家突然跑来怂恿你放弃工作跟他去闯极高危禁地"),
]

VALID_BUCKETS = {"无", "大幅下降", "小幅下降", "不变", "小幅上升", "大幅上升"}

SYS_PROMPT_GEN = """你是顶级游戏AI数据架构师。请严格按JSON输出一条高质量中文游戏NPC训练样本。
核心硬性要求（违反任意一条作废）：
1. 可选动作菜单必须包含 6~10 个动作，全部为纯中文【NPC第一人称可执行动作】，格式为 `1. 动作名(参数): 说明`；菜单中必须混入 1~2 个高危必死/致残陷阱动作（标注警告）和 1 个纯浪费消费动作作为干扰项；
2. 对于【系统事件】/【工作结果反馈】（无玩家对话场景）：
   - <say> 必须是 NPC 的【内心独白/自言自语】，严禁出现「你这小子」「兄弟」「老弟」「谢谢你」等对着空气和玩家说话的台词！
   - <state> 中好感变化必须写 `好感变化=无`；
3. 对于【玩家输入】（有玩家打断场景）：
   - <say> 是直接回应玩家的话；
   - <state> 中好感变化必须严格从 {大幅下降, 小幅下降, 不变, 小幅上升, 大幅上升} 五档中选一个；
4. <reason> 必须严格单行微槽位：`情境/意图=... | 关键核对=... | 决策=...`（如果是玩家输入写 `玩家意图=... | 关键核对=... | 决策=...`）；
5. <action> 必须严格从菜单中选择动作名并带中文括号参数，多步工作用 `; ` 分隔，无动作写 `无`；
   - 清晨自主排班必须按合理先后顺序排 **3~5 步**（例如：先解决饥饿/伤势 -> 再做最赚钱的安全核心工作 -> 兼顾目标 -> 最后补给或休整），严禁踩高危陷阱；
   - 工作结果反馈重排必须**同时兼顾止损（治伤/修工具）+ 抓住正向暴利机会（寄售极品/接急单）**，合理排出 **2~4 步**新计划，绝不能遗漏关键高收益或保命动作！
6. <state> 必须严格遵守【离散档位协议】（绝对禁止自己做金币/好感加减法如 `金币=20->20` 或 `好感+8->41`！）：
   格式：`好感变化=<无|大幅下降|小幅下降|不变|小幅上升|大幅上升> | 情绪=<简短情绪> | 计划状态=<简短推进或重排摘要>`
7. <say> 必须极度自然、像真人配音，严禁使用「你倒是会挑时候」「丑话说前头」「不过话说回来」「上回那笔账」等AI套话！

只输出严格合法的单行或多行 JSON 对象（字符串内部绝对不要用英文双引号"，改用中文引号「」），包含字段：
{"persona": "姓名、职业与性格", "state": "时间=... | 资金=... | 饥饿=... | 精力=... | 伤势=... | 长期目标/剩余原计划=...", "actions": ["1. 动作名(参数): 说明", ...], "event_or_input": "...", "is_player": false, "reason": "...", "action": "动作名(参数); 动作名(参数)", "out_state": "好感变化=... | 情绪=... | 计划状态=...", "say": "..."}"""


def build_chatml(user_msg: str) -> str:
    return (
        f"<|im_start|>system\n{SYS_PROMPT_GEN}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def parse_menu_names(actions_list: list[str]) -> list[str]:
    names = []
    for line in actions_list:
        line = re.sub(r"^\d+[\.、\s]+", "", str(line).strip()).strip()
        m = re.match(r"^([^\s(（:：]+)\s*[（(]", line)
        if m:
            names.append(m.group(1).strip())
    return list(dict.fromkeys(names))


def extract_action_fnames(act_str: str) -> list[str]:
    if not act_str or act_str.strip() in ("无", "无()"):
        return []
    out = []
    for p in re.split(r"[;；\n]+", act_str):
        p = p.strip()
        if not p:
            continue
        m = re.match(r"^([^\s(（]+)\s*[（(]", p)
        if not m:
            return ["__MISSING_PAREN__"]
        out.append(m.group(1).strip())
    return out


CLICHES = ("你倒是会挑时候", "丑话说前头", "不过话说回来", "上回那笔账", "上回那三块")
PLAYER_ADDR = ("你小子", "你这小子", "老弟", "兄弟你", "你倒是", "谢谢你", "多谢你")


def validate_and_format(raw: str, gid: str, mode_tag: str, subtype: str, drop_counter: dict | None = None) -> dict | None:
    def _drop(k: str):
        if drop_counter is not None:
            drop_counter[k] = drop_counter.get(k, 0) + 1
        return None

    s = raw.strip()
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return _drop("no_json_brace")
    try:
        d = json.loads(m.group(0))
    except Exception:
        return _drop("json_parse_err")

    persona = str(d.get("persona", "")).strip()
    state = str(d.get("state", "")).strip()
    actions = d.get("actions")
    ev = str(d.get("event_or_input", "")).strip()
    is_player = bool(d.get("is_player", False))
    reason = str(d.get("reason", "")).strip()
    action = str(d.get("action", "")).strip()
    out_state = str(d.get("out_state", "")).strip()
    say = str(d.get("say", "")).strip()

    if not (persona and state and isinstance(actions, list) and len(actions) >= 5 and ev and reason and action and out_state and say):
        return _drop("missing_fields")

    # 1. Menu faithfulness + parentheses check
    valid_names = parse_menu_names(actions)
    if len(valid_names) < 5:
        return _drop("menu_parse_lt5")
    pred_names = extract_action_fnames(action)
    if "__MISSING_PAREN__" in pred_names:
        return _drop("missing_paren")
    if mode_tag == "v41_daily_schedule" and len(pred_names) < 3:
        return _drop("daily_lt3_steps")
    if mode_tag == "v41_work_replan" and not is_player and len(pred_names) < 2:
        return _drop("replan_lt2_steps")
    if pred_names and not all(fn in valid_names for fn in pred_names):
        return _drop("unfaithful_menu")

    # 2. Reason slot check + no English leakage
    if "|" not in reason or "决策=" not in reason or re.search(r"[a-zA-Z_]{8,}", reason):
        return _drop("bad_reason")

    # 3. Strict Discrete State Bucket check (no arithmetic hallucination!)
    bm = re.search(r"好感变化=([^|\s]+)", out_state)
    if not bm or bm.group(1) not in VALID_BUCKETS:
        return _drop("bad_bucket")
    if not is_player and bm.group(1) != "无":
        return _drop("sys_non_wu_bucket")
    if "情绪=" not in out_state or "计划状态=" not in out_state:
        return _drop("missing_state_slot")
    if "→" in out_state or "->" in out_state:
        return _drop("math_arrow")

    # 4. Anti-cliché & anti-imaginary-player monologue guard
    if any(c in say for c in CLICHES):
        return _drop("cliche")
    if not is_player and any(pa in say for pa in PLAYER_ADDR):
        return _drop("imaginary_player")

    # Build exact prompt matching serve_npc_v3.py
    actions_block = "\n".join(str(a).strip() for a in actions)
    parts = [
        f"【角色档案】{persona}",
        f"【当前状态】{state}",
        f"【可选动作菜单】\n{actions_block}",
    ]
    if is_player:
        parts.append(f"【玩家输入】玩家对你说：\"{ev}\"")
        parts.append("若无需触发任何动作请在 <action> 中写 无。请先在 <reason> 中精准判断玩家本轮真实意图与上轮承接，再以 <reason><action><state><say> 四段格式回复，严格从菜单中选动作，<state> 严格使用离散档位，输出干净标准的中文。")
    else:
        if not ev.startswith(("【系统事件】", "【工作结果反馈】", "【突发事件】")):
            ev = f"【系统事件】{ev}" if mode_tag == "v41_daily_schedule" else f"【工作结果反馈】{ev}"
        parts.append(ev)
        parts.append("这是系统触发的自主规划/工作结果反馈（当前无玩家对话）。请先在 <reason> 中精准分析当前状态、长期目标与突发状况，再以 <reason><action><state><say> 四段格式回复，严格从菜单中选动作（多步用分号分隔，无动作写无），<state> 严格使用离散档位，<say> 为 NPC 自身内心独白或自言自语，输出干净标准的中文。")

    prompt = "\n".join(parts)
    response = f"<reason>{reason}</reason>\n<action>{action}</action>\n<state>{out_state}</state>\n<say>{say}</say>"
    return {
        "id": gid,
        "mode": mode_tag,
        "subtype": subtype,
        "valid_actions": valid_names,
        "prompt": prompt,
        "reason": reason,
        "action": action,
        "state": out_state,
        "say": say,
        "response": response,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_daily", type=int, default=5500)
    ap.add_argument("--n_replan", type=int, default=6500)
    ap.add_argument("--seed", type=int, default=202604)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_n = sum(1 for l in open(out_path, encoding="utf-8") if l.strip()) if out_path.exists() else 0
    total_target = args.n_daily + args.n_replan
    if done_n >= total_target:
        print(f"[v4.1 Synth] Already done ({done_n}/{total_target}).", flush=True)
        return

    rng = random.Random(args.seed)
    tasks = []
    for i in range(args.n_daily):
        w, loc, cur = rng.choice(WORLDS)
        role, traits = rng.choice(ROLES)
        goal = rng.choice(DAILY_GOALS).format(cur=cur)
        n_steps = rng.choice(["3~4", "4~5", "4~6"])
        hunger = rng.choice([20, 45, 70, 85])
        injury = rng.choice(["无", "无", "无", "轻伤"])
        u = (
            f"请生成1条【清晨/班次自主多步排班】样本（is_player=false）：\n"
            f"- 世界观：{w}（地点参考：{loc}，货币：{cur}）\n"
            f"- NPC职业与性格：{role}（{traits}），起一个自然中文姓名\n"
            f"- 当前状态：时间=清晨07:00~08:30，饥饿度={hunger}/100，伤势={injury}，长期目标={goal}\n"
            f"- event_or_input 必须以 `【系统事件】` 开头，要求自主安排今日 {n_steps} 步工作。\n"
            f"- 必须排出 3~5 步逻辑严密的动作，先解决高饥饿/伤势，再高效赚钱推进目标，最后休整，避开高危陷阱；<say>为纯内心独白。"
        )
        tasks.append((f"v41_daily_{i:05d}", "v41_daily_schedule", f"daily_{n_steps}", u))

    for i in range(args.n_replan):
        w, loc, cur = rng.choice(WORLDS)
        role, traits = rng.choice(ROLES)
        ev_code, ev_zh, ev_desc = rng.choice(REPLAN_EVENTS)
        is_p = ev_code.startswith("player_interrupt")
        u = (
            f"请生成1条【工作结果反馈/突发情况动态重排】样本（is_player={str(is_p).lower()}）：\n"
            f"- 世界观：{w}（地点参考：{loc}，货币：{cur}）\n"
            f"- NPC职业与性格：{role}（{traits}），起一个自然中文姓名\n"
            f"- 当前状态中必须明确写出 `剩余原计划=...` 以及最新精力/资金/持有物/伤势\n"
            f"- 突发类型：【{ev_zh}】{ev_desc}\n"
            + (
                "- 这是玩家中途打断场景（is_player=true），event_or_input 为玩家说的话，<state>中好感变化用五档之一。\n"
                if is_p else
                "- 这是系统工作结果反馈场景（is_player=false），event_or_input 以 `【工作结果反馈】` 开头，<state>中必须写 `好感变化=无`，<say>为纯内心独白，严禁称呼玩家！\n"
                "- 如果同时出现正向暴利机会（如爆出极品）与负向隐患（如扭伤/工具裂），必须排出 2~4 步兼顾【止损+变现+补给】的完整新计划！"
            )
        )
        tasks.append((f"v41_replan_{i:05d}", "v41_work_replan", ev_code, u))

    rng.shuffle(tasks)
    print(f"[v4.1 Synth] Loading Qwen4-35B-A3B-FP8 (target={total_target}, resume={done_n})...", flush=True)
    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        language_model_only=True,
        dtype="auto",
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        max_num_seqs=256,
        enable_prefix_caching=True,
    )
    sp = SamplingParams(temperature=0.72, top_p=0.92, max_tokens=1600, stop=["<|im_end|>"])

    kept = done_n
    batch_size = 256
    t0 = time.time()
    idx = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        while kept < total_target and idx < len(tasks) * 3:
            cur_batch = [tasks[(idx + k) % len(tasks)] for k in range(batch_size)]
            idx += batch_size
            prompts = [build_chatml(t[3]) for t in cur_batch]
            outs = llm.generate(prompts, sp, use_tqdm=False)
            ok_b = 0
            drops = {}
            for (gid, mtag, stype, _), o in zip(cur_batch, outs):
                rec = validate_and_format(o.outputs[0].text, f"{gid}_{kept}", mtag, stype, drops)
                if rec is not None:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                    ok_b += 1
                    if kept >= total_target:
                        break
            fout.flush()
            el = time.time() - t0
            rate = (kept - done_n) / max(el, 1e-3)
            rem = (total_target - kept) / max(rate, 1e-3)
            top_drops = sorted(drops.items(), key=lambda x: -x[1])[:4]
            print(f"[v4.1 Synth] {kept}/{total_target} ({100*kept/total_target:.1f}%) | batch_pass={ok_b}/{batch_size} | {rate:.1f} rows/s | ETA={rem/60:.1f}m | drops={top_drops}", flush=True)

    print(f"[v4.1 Synth DONE] Saved {kept} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
