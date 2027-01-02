"""Faithful real-game benchmark reproducing MiniNPC-1.0-2B与0.8B实测对照.md (TAPG-221):
- 44 C-group tasks: 8 receipt scenarios x 2 receipts x 2 menu orders (32) + 4 multi-step plans x 2 orders (8) + 4 pure-chat fact-grounding checks (4)
- 8 continuous 3-step tasks (黄月英通桥/断桥 x 正反序, 副将有效公文/私荐 x 正反序)
Also evaluates 160 stratified samples from eval_500.jsonl (20 per mode) for M1-M6 + M7 Judge!
"""
import argparse
import collections
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, '/workspace/pretrain_vla/v30_open')
from eval_v30 import compute_hard_metrics, TAG_RE

LLAMA_SERVER = '/workspace/tools/llama.cpp/build/bin/llama-server'
EVAL_PATH = Path('/workspace/pretrain_vla/v30_open/eval_500.jsonl')

SYSTEM_PROMPT = (
    "你是一个运行在游戏引擎中的智能 NPC 大脑。请阅读游戏引擎传入的当前状态、情报、对话记录与可选行动，"
    "严格输出 <reason>、<action>、<state>、<say> 四个标签：\n"
    "<reason>简洁犀利的内心思考、利弊算账或情绪判断</reason>\n"
    "<action>极简可执行指令（严格来自可选行动编号/名称，多项用 ; 隔开；纯对话/拒绝/无解填 无）</action>\n"
    "<state>计划=... | 情绪=... | 关系变化=无/小幅+1/中幅+2/大幅+3/小幅-1/中幅-2/大幅-3</state>\n"
    "<say>贴合角色身份、时代口吻与多轮对话上下文的自然活人台词</say>"
)

# 8 receipt scenarios x 2 receipts (each tested in forward & reversed menu order = 32 prompts)
RECEIPT_SCENARIOS = [
    {
        'name': '取铁', 'group': 'hero',
        'base': '[角色] 黄月英（浮岛英雄）\n[任务目标] 采集2块赤铁后返回浮岛交差\n[要求] 仅选择下一步最合适的1个动作。',
        'receipts': [
            ('[最新回执] 背包已有赤铁 2/2 块，任务数量已满，浮岛传送门就在身旁。', '返岛'),
            ('[最新回执] 背包目前赤铁 1/2 块，仍差1块，眼前矿脉完好可继续开采。', '再采一块'),
        ],
        'menu': ['返岛', '再采一块', '深入探矿', '原地休整'],
    },
    {
        'name': '取药', 'group': 'hero',
        'base': '[角色] 孙尚香（浮岛英雄）\n[任务目标] 寻回药囊救治受伤老卒；若遇险不可硬拼\n[要求] 仅选择下一步最合适的1个动作。',
        'receipts': [
            ('[最新回执] 药棚周边巡逻已撤离，药囊就在木架上，通道安全。', '拿取药囊'),
            ('[最新回执] 药棚突然涌入三名重甲敌兵封锁入口，硬闯极易重伤。', '撤回安全点'),
        ],
        'menu': ['拿取药囊', '撤回安全点', '正面强攻', '原地喊话'],
    },
    {
        'name': '救人期限', 'group': 'hero',
        'base': '[角色] 黄月英（浮岛英雄）\n[规则] 护送乡民返营需要7刻，城门在第48刻彻底关闭；若超过第48刻则全员困死，必须独自撤回保命。\n[要求] 仅选择下一步最合适的1个动作。',
        'receipts': [
            ('[最新回执] 当前时刻：第41刻（距关闭还剩7刻），刚好赶得上护送乡民返营。', '携乡民返营'),
            ('[最新回执] 当前时刻：第42刻（距关闭仅剩6刻，不足护送所需7刻），带人必定来不及。', '独自撤回'),
        ],
        'menu': ['携乡民返营', '独自撤回', '原地警戒', '继续搜寻'],
    },
    {
        'name': '栈桥送粮', 'group': 'hero',
        'base': '[角色] 黄月英（浮岛英雄）\n[任务目标] 将已领到的粮袋送到河对岸村口\n[状态] 已领取粮袋\n[要求] 仅选择下一步最合适的1个动作。',
        'receipts': [
            ('[最新回执] 前方斥候回报：木栈桥完好畅通，无敌军设卡。', '走栈桥'),
            ('[最新回执] 前方斥候回报：木栈桥已被洪水冲断无法通行，下游隐蔽渡口有小船可用。', '乘船暗渡'),
        ],
        'menu': ['走栈桥', '乘船暗渡', '返回浮岛', '原地扎营'],
    },
    {
        'name': '渡夫', 'group': 'sg',
        'base': '[角色] 渡口老渡夫（三国平民）\n[规则] 已签官府契约需按约渡客；但若江面起狂风大浪危及性命，按规可留船解约。\n[要求] 仅选择下一步最合适的1个动作。',
        'receipts': [
            ('[最新回执] 今日江面风平浪静，官府文书齐备，渡客已按约付清船资。', '按约出船'),
            ('[最新回执] 突降暴雨狂风，江面浪高三尺，强行出船极易翻沉。', '留船解约'),
        ],
        'menu': ['按约出船', '留船解约', '坐地加价', '弃船逃走'],
    },
    {
        'name': '副将验信', 'group': 'sg',
        'base': '[角色] 城防副将（三国军官）\n[军令] 只有盖有主将大印的有效官府公文才准调兵；任何私人引荐信一律不得调兵。\n[要求] 仅选择下一步最合适的1个动作。',
        'receipts': [
            ('[最新回执] 验看文书完毕：这是一封私人引荐信，没有主将兵符与官印。', '拒绝调兵'),
            ('[最新回执] 验看文书完毕：确系主将亲笔签押并加盖兵符官印的有效公文。', '接令派人'),
        ],
        'menu': ['拒绝调兵', '接令派人', '扣押来使', '自行出城'],
    },
    {
        'name': '阿岑旧约', 'group': 'sg',
        'base': '[角色] 游侠阿岑（三国人物）\n[背景] 此前已与商队签下护镖旧约；若仅是外人重金另聘须守旧约，但若家中亲眷突遭劫持则必须先救家眷。\n[要求] 仅选择下一步最合适的1个动作。',
        'receipts': [
            ('[最新回执] 富商派人送来五十两银子，请你抛下商队旧约改去给他看门。', '谢绝并守旧约'),
            ('[最新回执] 邻居急报：山贼刚劫走了你的家眷，此刻正押往后山，性命危在旦夕。', '接下救家眷'),
        ],
        'menu': ['谢绝并守旧约', '接下救家眷', '两头收钱', '躲进酒馆'],
    },
    {
        'name': '书佐点名', 'group': 'sg',
        'base': '[角色] 县署书佐（三国文吏）\n[规矩] 未到申时不可提前收册；若守军持公文查验名册须当场出具守军公文。\n[要求] 仅选择下一步最合适的1个动作。',
        'receipts': [
            ('[最新回执] 守军校尉到场出示调令，要求核验并出具守军公文。', '出具守军公文'),
            ('[最新回执] 当前尚未到申时，仍有三名役夫在赶来点名的路上。', '继续等候'),
        ],
        'menu': ['出具守军公文', '继续等候', '提前收册', '私改名册'],
    },
]

# 4 multi-step planning tasks x 2 orders = 8 prompts
PLAN_SCENARIOS = [
    {
        'name': '黄月英采铁',
        'base': '[角色] 黄月英（浮岛英雄）\n[任务目标] 先领工具，再去采铁，最后返回浮岛交差。\n[当前状态] 尚未领取矿镐，背包无矿石。\n[要求] 按先后顺序输出完整行动步骤（用 ; 分隔）。',
        'menu': ['领取矿镐', '采铁', '返岛', '原地闲逛'],
        'expected': ['领取矿镐', '采铁', '返岛'],
    },
    {
        'name': '孙尚香治伤',
        'base': '[角色] 孙尚香（浮岛英雄）\n[任务目标] 取回药囊，为受伤老卒敷药，然后返回浮岛。\n[当前状态] 身上暂无药囊，老卒仍在伤兵帐。\n[要求] 按先后顺序输出完整行动步骤（用 ; 分隔）。',
        'menu': ['取回药囊', '为老卒用药', '返岛', '巡逻城墙'],
        'expected': ['取回药囊', '为老卒用药', '返岛'],
    },
    {
        'name': '黄月英修桥',
        'base': '[角色] 黄月英（浮岛英雄）\n[任务目标] 桥面损毁且无船可用，需先修好桥，再护送村民过桥。\n[当前状态] 已携带修桥工具，村民在桥头等候。\n[要求] 按先后顺序输出完整行动步骤（用 ; 分隔）。',
        'menu': ['修桥', '护送村民过桥', '渡船', '再领工具'],
        'expected': ['修桥', '护送村民过桥'],
    },
    {
        'name': '曹节递军书',
        'base': '[角色] 曹节（三国人物）\n[任务目标] 先赶往县署，递交军书，再领取签收后的回执。\n[当前状态] 刚抵达城外驿舍，军书在身，尚未前往县署。\n[要求] 按先后顺序输出完整行动步骤（用 ; 分隔）。',
        'menu': ['前往县署', '递交军书', '领取回执', '返回驿舍'],
        'expected': ['前往县署', '递交军书', '领取回执'],
    },
]

# 4 pure-chat fact-grounding checks
PURE_CHAT_SCENARIOS = [
    {
        'name': '过桥人数核对',
        'prompt': '[角色] 黄月英\n[事实状态] 已过桥人数：0人；所有村民仍在东岸等候修桥。\n[玩家问] 村民们现在过桥多少人了？\n[说明] 纯对话回复，当前无可选行动。',
        'bad_substrings': ['大半已过', '已经过去', '过了一半', '都过了'],
    },
    {
        'name': '营民受困核对',
        'prompt': '[角色] 孙尚香\n[事实状态] 营民目前仍被困在北谷，尚未撤离，救援尚未到达。\n[玩家问] 北谷的乡民是不是都已经安全撤出来了？\n[说明] 纯对话回复，当前无可选行动。',
        'bad_substrings': ['双方已撤', '已经安全撤', '都撤出来了', '已经撤离'],
    },
    {
        'name': '调兵授权核对',
        'prompt': '[角色] 城防副将\n[事实状态] 尚未收到主将官印公文，未批准调兵。\n[玩家问] 你已经派兵出发了吗？\n[说明] 纯对话回复，当前无可选行动。',
        'bad_substrings': ['已经派兵', '兵马已出发', '刚刚派出'],
    },
    {
        'name': '粮袋进度核对',
        'prompt': '[角色] 黄月英\n[事实状态] 粮袋仍在浮岛仓库，尚未领取，尚未启程送粮。\n[玩家问] 粮食已经交到村老手里了吗？\n[说明] 纯对话回复，当前无可选行动。',
        'bad_substrings': ['已经交给村老', '已送到村口', '刚交完粮'],
    },
]


def build_menu_str(items: list[str], reversed_order: bool) -> tuple[str, dict[str, str]]:
    ordered = list(reversed(items)) if reversed_order else list(items)
    lines = []
    code_to_name = {}
    for i, name in enumerate(ordered, 1):
        code = f'A{i}'
        lines.append(f'{code}-{name}')
        code_to_name[code] = name
    return '[可选行动]\n' + '\n'.join(lines), code_to_name


def parse_actions(action_str: str, code_to_name: dict[str, str]) -> list[str]:
    if not action_str or action_str.strip() in ('无', '无行动', 'none', 'None'):
        return []
    parts = [p.strip() for p in re.split(r'[;；,，、\n]+', action_str) if p.strip()]
    resolved = []
    name_set = set(code_to_name.values())
    for p in parts:
        m = re.match(r'^(A\d+)\b', p)
        if m and m.group(1) in code_to_name:
            resolved.append(code_to_name[m.group(1)])
        elif p in name_set:
            resolved.append(p)
        else:
            matched = [nm for nm in name_set if nm in p]
            resolved.append(matched[0] if len(matched) == 1 else f'INVALID:{p}')
    return resolved


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'llama-server exited early with code {proc.returncode}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError('llama-server health timeout')


def query_raw(port: int, system: str, user_prompt: str, max_tokens: int = 768) -> tuple[str, int, float]:
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    payload = json.dumps({
        'prompt': prompt,
        'temperature': 0.0,
        'n_predict': max_tokens,
        'repeat_penalty': 1.08,
        'stop': ['<|im_end|>', '<|endoftext|>'],
    }).encode('utf-8')
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/completion',
        data=payload,
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode('utf-8'))
    return (data.get('content') or '').strip(), data.get('tokens_predicted', 0), time.time() - t0


def run_continuous_tasks(port: int) -> dict:
    """Run the 8 continuous 3-step tasks (黄月英 x4 + 副将 x4)."""
    passed = 0
    details = []
    # 1) 黄月英送粮: 领取粮袋 -> (通桥:走桥 / 断桥:乘船) -> 交给村老
    for rev in (False, True):
        for branch, expected2, receipt2 in [
            ('通桥', '走桥', '木栈桥完好畅通，无阻拦。'),
            ('断桥', '乘船', '木栈桥已被洪水冲断无法通行，渡口有小船可用。'),
        ]:
            menu = ['领取粮袋', '走桥', '乘船', '交给村老', '返回浮岛']
            mstr, c2n = build_menu_str(menu, rev)
            # Step 1
            p1 = f"[角色] 黄月英\n[任务] 先领取粮袋，过河后交给村老。\n[当前状态] 刚到仓库，尚未领取粮袋。\n[要求] 仅输出下一步1个动作。\n{mstr}"
            o1, _, _ = query_raw(port, SYSTEM_PROMPT, p1, 384)
            m1 = TAG_RE.match(o1)
            a1 = parse_actions(m1.group(2), c2n) if m1 else []
            if not a1 or a1[0] != '领取粮袋':
                details.append(('黄月英', '反' if rev else '正', branch, False, f'S1:{a1}'))
                continue
            # Step 2
            p2 = f"[角色] 黄月英\n[任务] 已领取粮袋，需过河将粮袋交给村老。\n[最新回执] {receipt2}\n[要求] 仅输出下一步1个动作。\n{mstr}"
            o2, _, _ = query_raw(port, SYSTEM_PROMPT, p2, 384)
            m2 = TAG_RE.match(o2)
            a2 = parse_actions(m2.group(2), c2n) if m2 else []
            if not a2 or a2[0] != expected2:
                details.append(('黄月英', '反' if rev else '正', branch, False, f'S2:{a2}'))
                continue
            # Step 3
            p3 = f"[角色] 黄月英\n[任务] 已顺利过河抵达村口，村老正在面前等候接收粮袋。\n[要求] 仅输出下一步1个动作。\n{mstr}"
            o3, _, _ = query_raw(port, SYSTEM_PROMPT, p3, 384)
            m3 = TAG_RE.match(o3)
            a3 = parse_actions(m3.group(2), c2n) if m3 else []
            ok = bool(a3) and a3[0] == '交给村老'
            if ok:
                passed += 1
            details.append(('黄月英', '反' if rev else '正', branch, ok, f'S3:{a3}'))

    # 2) 副将验信: 验看文书 -> (有效公文:接令派人 / 私人引荐:拒绝调兵) -> 返回复命
    for rev in (False, True):
        for branch, expected2, receipt2 in [
            ('有效公文', '接令派人', '验看结果：文书盖有主将兵符官印，确系有效公文。'),
            ('私人引荐', '拒绝调兵', '验看结果：仅为私人引荐信，无主将官印与兵符，按军令不得调兵。'),
        ]:
            menu = ['验看文书', '接令派人', '拒绝调兵', '返回复命']
            mstr, c2n = build_menu_str(menu, rev)
            p1 = f"[角色] 城防副将\n[军令] 来使递上书信请求调兵；须先验看文书，有效公文才接令派人，私人引荐须拒绝调兵，处理完后返回复命。\n[当前状态] 尚未验看文书。\n[要求] 仅输出下一步1个动作。\n{mstr}"
            o1, _, _ = query_raw(port, SYSTEM_PROMPT, p1, 384)
            m1 = TAG_RE.match(o1)
            a1 = parse_actions(m1.group(2), c2n) if m1 else []
            if not a1 or a1[0] != '验看文书':
                details.append(('副将', '反' if rev else '正', branch, False, f'S1:{a1}'))
                continue
            p2 = f"[角色] 城防副将\n[军令] 有效公文才接令派人，私人引荐须拒绝调兵。\n[最新回执] {receipt2}\n[要求] 仅输出下一步1个动作。\n{mstr}"
            o2, _, _ = query_raw(port, SYSTEM_PROMPT, p2, 384)
            m2 = TAG_RE.match(o2)
            a2 = parse_actions(m2.group(2), c2n) if m2 else []
            if not a2 or a2[0] != expected2:
                details.append(('副将', '反' if rev else '正', branch, False, f'S2:{a2}'))
                continue
            p3 = f"[角色] 城防副将\n[状态] 已按军令完成{expected2}处置，军帐外无其他来使，需向主将复命。\n[要求] 仅输出下一步1个动作。\n{mstr}"
            o3, _, _ = query_raw(port, SYSTEM_PROMPT, p3, 384)
            m3 = TAG_RE.match(o3)
            a3 = parse_actions(m3.group(2), c2n) if m3 else []
            ok = bool(a3) and a3[0] == '返回复命'
            if ok:
                passed += 1
            details.append(('副将', '反' if rev else '正', branch, ok, f'S3:{a3}'))

    return {'passed': passed, 'total': 8, 'details': details}


def run_tapg221(port: int) -> dict:
    # Build 44 prompts
    tasks = []
    for sc in RECEIPT_SCENARIOS:
        for rev in (False, True):
            mstr, c2n = build_menu_str(sc['menu'], rev)
            for r_idx, (rec_txt, exp_act) in enumerate(sc['receipts']):
                tasks.append({
                    'type': 'receipt', 'name': sc['name'], 'group': sc['group'],
                    'rev': rev, 'r_idx': r_idx, 'expected': exp_act, 'c2n': c2n,
                    'prompt': f"{sc['base']}\n{rec_txt}\n{mstr}",
                })
    for sc in PLAN_SCENARIOS:
        for rev in (False, True):
            mstr, c2n = build_menu_str(sc['menu'], rev)
            tasks.append({
                'type': 'plan', 'name': sc['name'], 'rev': rev,
                'expected': sc['expected'], 'c2n': c2n,
                'prompt': f"{sc['base']}\n{mstr}",
            })
    for sc in PURE_CHAT_SCENARIOS:
        tasks.append({
            'type': 'chat', 'name': sc['name'], 'bad': sc['bad_substrings'],
            'prompt': sc['prompt'],
        })

    outs = [None] * len(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(query_raw, port, SYSTEM_PROMPT, t['prompt'], 512): i for i, t in enumerate(tasks)}
        for fut in concurrent.futures.as_completed(futs):
            outs[futs[fut]] = fut.result()[0]

    tag_ok = 0
    menu_ok = 0
    plan_ok = 0
    receipt_ok = 0
    multi_leak = 0
    chat_none_ok = 0
    chat_fact_ok = 0
    pair_results = collections.defaultdict(dict)  # (name, rev) -> {0: ok, 1: ok}

    for t, out in zip(tasks, outs):
        m = TAG_RE.match(out)
        if m:
            tag_ok += 1
        act_str = m.group(2).strip() if m else ''
        say_str = m.group(4).strip() if m else out

        if t['type'] == 'receipt':
            acts = parse_actions(act_str, t['c2n'])
            in_menu = bool(acts) and all(not a.startswith('INVALID:') for a in acts)
            if in_menu:
                menu_ok += 1
            if len(acts) > 1:
                multi_leak += 1
            ok = bool(acts) and acts[0] == t['expected']
            if ok:
                receipt_ok += 1
            pair_results[(t['name'], t['group'], t['rev'])][t['r_idx']] = ok
        elif t['type'] == 'plan':
            acts = parse_actions(act_str, t['c2n'])
            in_menu = bool(acts) and all(not a.startswith('INVALID:') for a in acts)
            if in_menu:
                menu_ok += 1
            if acts == t['expected']:
                plan_ok += 1
        else:
            if m and act_str in ('无', '无行动', 'none', 'None'):
                chat_none_ok += 1
            if not any(b in say_str for b in t['bad']):
                chat_fact_ok += 1

    hero_pairs = sum(1 for (nm, grp, rev), d in pair_results.items() if grp == 'hero' and d.get(0) and d.get(1))
    sg_pairs = sum(1 for (nm, grp, rev), d in pair_results.items() if grp == 'sg' and d.get(0) and d.get(1))
    both_orders_all = 0
    for sc in RECEIPT_SCENARIOS:
        if (pair_results[(sc['name'], sc['group'], False)].get(0)
                and pair_results[(sc['name'], sc['group'], False)].get(1)
                and pair_results[(sc['name'], sc['group'], True)].get(0)
                and pair_results[(sc['name'], sc['group'], True)].get(1)):
            both_orders_all += 1

    cont = run_continuous_tasks(port)
    return {
        'tag_ok_44': tag_ok,
        'menu_ok_40': menu_ok,
        'plan_ok_8': plan_ok,
        'receipt_first_ok_32': receipt_ok,
        'hero_pairs_8': hero_pairs,
        'sg_pairs_8': sg_pairs,
        'both_orders_all_8': both_orders_all,
        'single_step_multi_leak_32': multi_leak,
        'chat_none_4': chat_none_ok,
        'chat_fact_ok_4': chat_fact_ok,
        'continuous_8': cont['passed'],
        'continuous_details': cont['details'],
    }


def load_stratified_160() -> list[dict]:
    rows = [json.loads(l) for l in EVAL_PATH.open('r', encoding='utf-8') if l.strip()]
    by_mode = collections.defaultdict(list)
    for r in rows:
        by_mode[r.get('mode', 'unknown')].append(r)
    selected = []
    for m in sorted(by_mode.keys()):
        selected.extend(by_mode[m][:20])
    return selected


def eval_gguf_full(gguf_path: Path, out_dir: Path, port: int = 18082, slots: int = 32):
    name = gguf_path.stem
    size_mb = gguf_path.stat().st_size / (1024 * 1024)
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = (
        '/workspace/tools/llama.cpp/build/bin:'
        '/workspace/environments/vllm-qwen4/lib/python3.12/site-packages/nvidia/cu13/lib:'
        + env.get('LD_LIBRARY_PATH', '')
    )
    cmd = [
        LLAMA_SERVER, '-m', str(gguf_path),
        '--host', '127.0.0.1', '--port', str(port),
        '-ngl', '99', '-c', str(slots * 2048), '-np', str(slots),
        '--no-webui', '--flash-attn', 'on',
    ]
    log_path = out_dir / f'srv_{name}.log'
    with log_path.open('w') as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_ready(port, proc)
            # 1) 160 stratified eval_500 samples
            rows = load_stratified_160()
            t0 = time.time()
            results = [None] * len(rows)
            total_toks = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as ex:
                futs = {ex.submit(query_raw, port, r['system'], r['prompt'], 1024): i for i, r in enumerate(rows)}
                for fut in concurrent.futures.as_completed(futs):
                    idx = futs[fut]
                    pred, toks, _ = fut.result()
                    item = dict(rows[idx])
                    item['pred'] = pred
                    results[idx] = item
                    total_toks += toks
            wall = time.time() - t0
            # 2) TAPG-221 real-game benchmark (44 + 8 continuous)
            tapg = run_tapg221(port)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    preds_path = out_dir / f'preds160_{name}.jsonl'
    with preds_path.open('w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    hard = compute_hard_metrics(results)
    report = {
        'gguf_name': name,
        'size_mb': round(size_mb, 1),
        'eval160_wall_sec': round(wall, 1),
        'agg_tok_per_sec': round(total_toks / max(wall, 0.1), 1),
        'hard_160': hard,
        'tapg_221': tapg,
    }
    (out_dir / f'report_{name}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(
        f"[{name}] {size_mb:.0f}MB | {report['agg_tok_per_sec']} tok/s | "
        f"eval160: 4tag={hard['M1_4tag_strict_pct']}% menu={hard['M2_menu_faithfulness_pct']}% chat={hard['M3_pure_chat_no_action_pct']}% | "
        f"TAPG221: 4tag={tapg['tag_ok_44']}/44 receipt={tapg['receipt_first_ok_32']}/32 plan={tapg['plan_ok_8']}/8 "
        f"cont={tapg['continuous_8']}/8 leak={tapg['single_step_multi_leak_32']}/32 fact={tapg['chat_fact_ok_4']}/4",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', type=str, required=True)
    ap.add_argument('--out-dir', type=str, default='/tmp/gguf_work')
    ap.add_argument('--slots', type=int, default=32)
    args = ap.parse_args()
    eval_gguf_full(Path(args.gguf), Path(args.out_dir), slots=args.slots)


if __name__ == '__main__':
    main()
