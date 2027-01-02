"""Interactive Multi-Genre Open-KV Sandbox on Port 9000 for Mini-NPC-2B (v30_open)."""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/workspace/pretrain_vla/v45')
sys.path.insert(0, '/workspace/pretrain_vla/v25')

import torch
import sft
from transformers.models.qwen3_5 import modeling_qwen3_5 as mm
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from causal_conv1d import causal_conv1d_fn

mm.causal_conv1d_fn = lambda x, w, b, activation=None, **kw: causal_conv1d_fn(x, w, b, activation=activation)
mm.torch_chunk_gated_delta_rule = chunk_gated_delta_rule

CKPT_PATH = '111evan09/MiniNPC-1.0-2B'
LOG_PATH = Path('./demo_logs.jsonl')

NPC_SYS = (
    "你是一个运行在游戏引擎中的智能 NPC 大脑。请阅读游戏引擎传入的当前状态、情报、对话记录与可选行动，"
    "严格输出 <reason>、<action>、<state>、<say> 四个标签：\n"
    "<reason>简洁犀利的内心思考、利弊算账或情绪判断</reason>\n"
    "<action>极简可执行指令（严格来自可选行动编号/名称，多项用 ; 隔开；纯对话/拒绝/无解填 无）</action>\n"
    "<state>计划=... | 情绪=... | 关系变化=无/小幅+1/中幅+2/大幅+3/小幅-1/中幅-2/大幅-3</state>\n"
    "<say>贴合角色身份、时代口吻与多轮对话上下文的自然活人台词</say>"
)

IM_START = '<|im_start|>'
IM_END = '<|im_end|>'
TAG_RE = re.compile(
    r'<reason>(.*?)</reason>\s*<action>(.*?)</action>\s*<state>(.*?)</state>\s*<say>(.*?)</say>',
    re.S,
)

PRESETS = {
    "daily_plan": {
        "title": "个人日常规划 · 见习铁匠阿木（多步排程+意外改期）",
        "kv": """[身份] 阿木 | 小镇铁匠铺见习学徒，做事踏实、重承诺、有攒钱开自己铺子的志向
[当前时间] 清晨 08:00（每晚 22:00 前必须回屋就寝）
[自身状态] 体力 85/100 | 饥饿度：刚吃过早饭（午时需吃午饭） | 现银 18两
[今日目标与承诺]
- 职业必做：下午 14:00~17:00 必须在铺子里替师傅看炉打铁（旷工会被扣工钱）
- 邻里承诺：昨晚答应村口王大婶今天帮忙修好她家漏水的水车（约需2小时）
- 个人志向：趁早市去集市买一块上等精铁，晚上抽空练习锻刀基本功
[今日可选行动]
D1-去早市采购上等精铁（耗时1.5小时，花费8两，早市10:30收摊）
D2-去村口帮王大婶修水车（耗时2小时，耗体力25，兑现承诺）
D3-在酒馆吃午饭歇脚（耗时1小时，花费2两，恢复体力30）
D4-下午按时回铺子替师傅看炉打铁（14:00~17:00，耗体力35，得工钱6两）
D5-傍晚在后院练习锻刀基本功（耗时1.5小时，耗体力20，推进志向）
D6-去茶馆听书摸鱼（耗时2小时，花费3两，放松心情）
D7-提前回屋睡觉（恢复体力，但会耽误白日安排）""",
        "sample_user": "阿木早啊！你今天打算怎么安排这一天？别忘了下午还得看炉子呢。",
        "sample_event": "【执行回执】D1采购失败：早市精铁摊主今天没出摊，白跑一趟耗时1小时；同时天空突然下起暴雨，村口河水暴涨，现在去修水车有滑倒受伤风险！"
    },
    "event_replan": {
        "title": "事件回执重排 · 护镖队长林震（失败反馈+止损改道）",
        "kv": """[身份] 林震 | 镇远镖局护镖队长，沉稳老练、把弟兄性命和镖货信誉放第一位
[原定计划] 按原计划今日申时前走黑风峡近道赶到青州城交镖，晚间领赏休整
[队伍与物资] 镖师4人（1人左腿扭伤行动变慢） | 马车2辆（1辆车轴出现裂纹） | 干粮仅剩1日份 | 盘缠35两
[上轮执行回执] 探路哨兵刚回报：黑风峡昨晚山体滑坡彻底堵死通道，且峡口外发现十余名陌生山贼蹲守，原定走近道的计划已彻底行不通！
[当前可选行动]
E1-强行闯黑风峡并尝试人工清障（极高风险，大概率遭伏击且车轴易断）
E2-立刻改道绕行官道（多耗时1.5天，较安全，但干粮不够需中途补给）
E3-就近退回五里外的白石镇修车轴并采买2日干粮（耗时半天，花费12两）
E4-弃车让轻骑带贵重主镖强行突围（会损失大件普通镖货，赔付违约金20两）
E5-派快马提前去青州城向雇主报备延期缘由（花费3两，可保商誉免违约）
E6-原地扎营观望一晚再说（耗光最后1日干粮，夜间易遭偷袭）""",
        "sample_user": "林头儿，黑风峡塌了还有贼人蹲点，马车轴也裂了，弟兄们都在等你拿主意，咱们接下来怎么走？",
        "sample_event": "【新回执】刚退到白石镇口，车行老板说修车轴至少要等到明天上午，且镇上粮价临时涨了一倍（买2日干粮要花18两）。"
    },
    "three_kingdoms": {
        "title": "三国争霸 · 吴侯孙权（外交与军情）",
        "kv": """[君主] 孙权·吴侯 | 沉稳老练、城府深沉、喜怒不形于色
[己方实力] 兵力八万，水军精锐，存粮足支半年
[前线态势] 己方大军屯于江陵外围，敌军守城甚严
[情报密报] 斥候急报：敌将曹仁率援军两万已过襄阳，距此仅三日路程；来使所言割城恐为缓兵之计
[来者身份] 敌国使者（玩家），双方正处交战状态
[可选政令]
P1-接受割城并即刻北退五里（若对方反悔将失进攻窗口）
P2-要求对方先交城池印信文书再议撤军（稳妥但对方可能拖延）
P3-扣留使者为质（激怒敌方，外交破裂）
P4-暗中传令水军连夜截击曹仁援军（需耗时两日，耗粮一成）
P5-按兵不动、虚与委蛇拖延试探（无额外消耗）""",
        "sample_user": "吴侯，我家主公诚意天地可鉴，愿割让江陵、夷陵二城，只求贵军即刻北退五里，免得生灵涂炭！",
        "sample_event": "【突发军情】后方急报：豫章粮道遭山越夜袭焚毁粮车五十辆，前线存粮只够撑半月！"
    },
    "romance": {
        "title": "恋爱养成 · 苏晚棠（傲娇拉扯）",
        "kv": """【角色】苏晚棠 | 大学二年级美术系，嘴硬心软、有点傲娇，很在意细节和守约
【关系与好感】好感 64/100 · 暧昧期 · 上周刚一起逛过画展
【今日经过】昨天说好晚上七点一起看电影，玩家临时爽约而且没提前说明原因，她在电影院门口干等了四十分钟。今天下午两点，玩家提着她最爱的那家抹茶千层蛋糕来找她。
【当前状态】正在画室收拾颜料，看见玩家进来故意没抬头，其实心里已经消了一大半气
【可选互动】
A1-收下蛋糕并顺势给台阶
A2-拒绝蛋糕并赶人
A3-约对方周末补看电影
A4-继续冷脸晾着""",
        "sample_user": "晚棠，昨天是我不对，临时出了点急事手机又没电了……我跑去城西给你买了你最爱吃的抹茶千层，别生我气了好不好？",
        "sample_event": "【突发状况】画室突然通知：明天上午九点要交期中油画作业，她还差最后两小时收尾。"
    },
    "shop": {
        "title": "模拟经营 · 炼金老板韦恩（讨价还价）",
        "kv": """[店主] 韦恩 | 奇幻炼金工坊老板，市井精明、重老客交情但绝不做亏本买卖
[商品成本] 月光恢复药水(稀有) | 单瓶成本45金币(原料+炉火人工共55金币) | 标价75金币 | 库存仅剩2瓶
[顾客关系] 玩家是镇上老熟人佣兵队长（好感68/100，三年累计消费超800金币，手下有六个兄弟）
[可选交易]
T1-按标价75金币成交
T2-友情价65金币成交（保本微利）
T3-以50金币亏本成交
T4-搭售方案：月光药水65金币 + 捆绑2瓶普通治疗药水(打包共80金币)
T5-拒绝出售""",
        "sample_user": "韦恩老哥，咱俩三年老交情了，50金币拿一瓶月光药水呗，回头我带手下六个兄弟天天来你这进货！",
        "sample_event": "【市场回执】商会刚刚贴出告示：月露草产地遭魔兽袭击，下周原料进价将暴涨三成！"
    },
    "blacksmith": {
        "title": "城镇日常 · 铁匠老周（正午12:30纯闲聊）",
        "kv": """[身份] 铁匠老周，四十出头，镇上打铁铺老板，脾气糙但心热、爱唠嗑
[当前时间] 正午12:30
[状态] 刚吃饱老婆做的红烧肉，坐在后院老槐树荫下摇蒲扇喝粗茶歇晌
[与玩家关系] 多年老熟人，常来铺子里修农具扯闲篇
[可选行动]
W1-回炉子边立刻开火打铁（大中午太热，体力-2）
W2-关门去睡觉（现在才中午12:30，并不困）
W3-盘点铁料账目""",
        "sample_user": "老周吃饱了没？这鬼天气热得要命，对了你听说镇东头老李家闺女昨天回门那排场没？你下午打算干啥去？",
        "sample_event": "【意外消息】隔壁张三跑来敲门：他订的那把镰刀明天一早急着收麦子用，问下午凉快了能不能赶出来。"
    },
    "scifi_json": {
        "title": "星际策略 · 殖民地总督沈牧（JSON KV + 函数指令）",
        "kv": """{"角色":"殖民地总督·沈牧（果断冷静、以大局为重）","当前态势":"B区主反应堆冷却管出现微裂纹泄漏，安全处置窗口约6小时","能源储备":"37%（仅够维持居住区最低供电）","民心指数":"61→38（谣言扩散，局部出现恐慌）","人口":"12,400","可选指令":["dispatch_repair(B区反应堆)","ration_power(居住区)","broadcast_calm()","evacuate_all(居住区)","trade_fuel(过境商船)"]}""",
        "sample_user": "总督！B区辐射读数正在缓慢上升，居住区已经有人听说泄漏在往港口挤了，我们是不是立刻全员撤离？",
        "sample_event": "【系统回执】工程队回报：B区备用冷却管库存损坏，抢修需额外从商船紧急采购密封件！"
    }
}

MODEL = None
TOK = None
STOP_IDS = None
LOCK = threading.Lock()


def load_model():
    global MODEL, TOK, STOP_IDS
    t0 = time.time()
    m, tok = sft.load(CKPT_PATH)
    m.config.use_cache = True
    m.bfloat16().eval().cuda()
    im_end_id = tok.convert_tokens_to_ids(IM_END)
    stop_ids = [tok.eos_token_id]
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)
    MODEL, TOK, STOP_IDS = m, tok, stop_ids
    print(f"Loaded Mini-NPC-2B (v30_open) in {time.time()-t0:.1f}s (stop_ids={stop_ids})", flush=True)


def run_infer(kv_text: str, history: list[dict], user_msg: str, event_msg: str, mode: str) -> dict:
    parts = [kv_text.strip()]
    if history:
        hist_lines = []
        for idx, turn in enumerate(history[-8:], 1):
            if turn.get('event'):
                hist_lines.append(f"第{idx}轮 系统/回执：{turn['event']}")
            if turn.get('user'):
                hist_lines.append(f"第{idx}轮 玩家：{turn['user']}")
            act_str = f"（执行动作：{turn['action']}）" if turn.get('action') and turn['action'] != '无' else ""
            if turn.get('say'):
                hist_lines.append(f"第{idx}轮 NPC{act_str}：{turn['say']}")
        parts.append("[历史进展与对话记录]\n" + "\n".join(hist_lines))
    if event_msg.strip():
        parts.append(f"[本轮突发事件/回执] {event_msg.strip()}")
    if user_msg.strip():
        parts.append(f"[玩家说] {user_msg.strip()}")
    elif not event_msg.strip():
        parts.append("[系统] 当前无人对话，请自主规划本轮决策。")

    full_prompt = "\n".join(parts)
    chat_text = (
        f"{IM_START}system\n{NPC_SYS}{IM_END}\n"
        f"{IM_START}user\n{full_prompt}{IM_END}\n"
        f"{IM_START}assistant\n"
    )

    t0 = time.time()
    with LOCK:
        enc = TOK(chat_text, return_tensors='pt', truncation=True, max_length=1800).to('cuda')
        in_len = enc.input_ids.shape[1]
        gen_kw = dict(
            max_new_tokens=768,
            use_cache=True,
            repetition_penalty=1.08,
            eos_token_id=STOP_IDS,
            pad_token_id=TOK.pad_token_id if TOK.pad_token_id is not None else TOK.eos_token_id,
        )
        if mode == 'natural':
            gen_kw.update(do_sample=True, temperature=0.45, top_p=0.9)
        else:
            gen_kw.update(do_sample=False)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = MODEL.generate(**enc, **gen_kw)
        raw = TOK.decode(out[0][in_len:], skip_special_tokens=True).strip()
    dt = time.time() - t0

    m = TAG_RE.search(raw)
    if m:
        parsed = {
            'ok': True,
            'reason': m.group(1).strip(),
            'action': m.group(2).strip(),
            'state': m.group(3).strip(),
            'say': m.group(4).strip(),
        }
    else:
        parsed = {'ok': False, 'reason': '', 'action': '', 'state': '', 'say': raw}

    rec = {
        'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'mode': mode,
        'prompt': full_prompt,
        'raw': raw,
        'parsed': parsed,
        'latency_s': round(dt, 2),
    }
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    return {'raw': raw, 'parsed': parsed, 'latency_s': round(dt, 2), 'prompt': full_prompt}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Mini-NPC-2B (v30_open) 多题材动态 KV 交互沙盒</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --accent:#38bdf8; --ok:#34d399; --warn:#fbbf24; --text:#e2e8f0; --muted:#94a3b8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:14px 20px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; background:#0b1220; }
  header h1 { margin:0; font-size:18px; color:#f8fafc; }
  .badge { font-size:12px; padding:3px 8px; border-radius:999px; background:#1e3a8a; color:#93c5fd; margin-left:8px; }
  .wrap { display:grid; grid-template-columns: 440px 1fr; height: calc(100vh - 58px); }
  @media (max-width: 960px) { .wrap { grid-template-columns: 1fr; height:auto; } }
  .left { border-right:1px solid var(--border); padding:14px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; }
  .right { display:flex; flex-direction:column; height:100%; overflow:hidden; }
  label { font-size:12px; color:var(--muted); font-weight:600; display:block; margin-bottom:4px; }
  select, textarea, input[type=text] { width:100%; background:#0b1220; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:9px 10px; font-size:13px; font-family:inherit; }
  textarea { resize:vertical; line-height:1.5; }
  .btn-row { display:flex; gap:8px; flex-wrap:wrap; }
  button { cursor:pointer; border:none; border-radius:8px; padding:8px 13px; font-size:13px; font-weight:600; transition:opacity .15s; }
  button:hover { opacity:.88; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .btn-primary { background:var(--accent); color:#082f49; }
  .btn-warn { background:var(--warn); color:#451a03; }
  .btn-ghost { background:#334155; color:#e2e8f0; }
  .chat { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:14px; }
  .msg { max-width:88%; border-radius:12px; padding:12px 14px; line-height:1.6; font-size:14px; }
  .msg-user { align-self:flex-end; background:#1d4ed8; color:#eff6ff; }
  .msg-event { align-self:center; background:#451a03; border:1px solid #b45309; color:#fde68a; font-size:13px; }
  .msg-npc { align-self:flex-start; background:var(--card); border:1px solid var(--border); width:100%; max-width:820px; }
  .npc-say { font-size:15px; color:#f8fafc; white-space:pre-wrap; margin-bottom:10px; }
  .meta-bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; font-size:12px; margin-bottom:8px; }
  .pill-act { background:#065f46; color:#a7f3d0; padding:3px 9px; border-radius:6px; font-family:monospace; font-weight:700; }
  .pill-act.none { background:#334155; color:#cbd5e1; }
  .pill-state { background:#1e293b; border:1px solid #475569; color:#cbd5e1; padding:3px 9px; border-radius:6px; }
  .pill-lat { color:var(--muted); margin-left:auto; }
  .act-fb { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; padding-top:8px; border-top:1px dashed #334155; }
  .btn-sm { padding:5px 10px; font-size:12px; border-radius:6px; }
  .btn-ok { background:#059669; color:#ecfdf5; }
  .btn-err { background:#dc2626; color:#fef2f2; }
  details { font-size:12.5px; color:#94a3b8; background:#0b1220; border-radius:8px; padding:7px 10px; margin-top:6px; }
  details summary { cursor:pointer; color:#7dd3fc; font-weight:600; }
  details pre { white-space:pre-wrap; margin:6px 0 0; font-family:inherit; line-height:1.5; }
  .composer { border-top:1px solid var(--border); padding:12px 16px; background:#0b1220; display:flex; flex-direction:column; gap:8px; }
  .composer-row { display:flex; gap:8px; }
  .composer-row input { flex:1; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Mini-NPC-2B (v30_open) 体验沙盒 <span class="badge">100K Open-KV · ChatML · 4-Tag</span></h1>
  </div>
  <div class="btn-row" style="align-items:center">
    <select id="decodeMode" style="width:auto">
      <option value="natural">自然模式 (temp=0.45, rep=1.08)</option>
      <option value="greedy">确定性模式 (greedy, rep=1.08)</option>
    </select>
    <button class="btn-ghost" onclick="clearChat()">清空对话(保留KV)</button>
  </div>
</header>

<div class="wrap">
  <div class="left">
    <div>
      <label>选择多题材预设（右侧 KV 可完全自由修改）</label>
      <select id="presetSel" onchange="loadPreset()"></select>
    </div>
    <div>
      <label>动态 KV 游戏引擎输入（支持 [KV] / 【手札】 / 冒号 / JSON+函数）</label>
      <textarea id="kvBox" rows="16"></textarea>
    </div>
    <div>
      <label>可选：注入突发事件 / 执行回执（留空则普通对话）</label>
      <textarea id="eventBox" rows="3" placeholder="例如：【突发军情】粮道遇袭，存粮仅剩十日！"></textarea>
      <div class="btn-row" style="margin-top:6px">
        <button class="btn-primary" onclick="sendTurn(true)">🧭 系统触发自主规划</button>
        <button class="btn-warn" onclick="fillAndSendEvent()">⚡ 一键注入突发事件/回执</button>
        <button class="btn-ghost" onclick="fillSampleEvent()">仅填入预设事件</button>
      </div>
    </div>
  </div>

  <div class="right">
    <div id="chat" class="chat"></div>
    <div class="composer">
      <div class="composer-row">
        <input id="userInput" type="text" placeholder="以玩家/使者/顾客身份输入自然对话，回车发送..." onkeydown="if(event.key==='Enter')sendTurn(false)"/>
        <button class="btn-ghost" onclick="fillSampleUser()">示例发言</button>
        <button id="sendBtn" class="btn-primary" onclick="sendTurn(false)">发送对话</button>
      </div>
    </div>
  </div>
</div>

<script>
let PRESETS = {};
let HISTORY = [];

async function init() {
  const res = await fetch('api/presets');
  PRESETS = await res.json();
  const sel = document.getElementById('presetSel');
  for (const [k, v] of Object.entries(PRESETS)) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = v.title;
    sel.appendChild(opt);
  }
  loadPreset();
}

function loadPreset() {
  const key = document.getElementById('presetSel').value;
  const p = PRESETS[key];
  document.getElementById('kvBox').value = p.kv;
  document.getElementById('eventBox').value = '';
  document.getElementById('userInput').value = p.sample_user;
  HISTORY = [];
  document.getElementById('chat').innerHTML = `<div class="msg msg-event">已切换预设：${p.title}。可以直接发送示例发言，或自由改写左侧动态 KV 状态！</div>`;
}

function fillSampleUser() {
  const p = PRESETS[document.getElementById('presetSel').value];
  document.getElementById('userInput').value = p.sample_user;
}

function fillSampleEvent() {
  const p = PRESETS[document.getElementById('presetSel').value];
  document.getElementById('eventBox').value = p.sample_event;
}

function fillAndSendEvent() {
  fillSampleEvent();
  sendTurn(true);
}

function sendActionReceipt(actionText, ok) {
  const box = document.getElementById('eventBox');
  if (ok) {
    box.value = `【动作执行回执·成功】你执行的「${actionText}」已顺利完成，时间向后推进，体力/资源按规则结算。请结合当前进展决定下一步动作。`;
    sendTurn(true);
  } else {
    box.value = `【动作执行回执·失败】你执行的「${actionText}」遭遇意外未能完成（例如突发变故/条件不满足），请立刻止损并重新规划后续动作。`;
    box.focus();
  }
}

function clearChat() {
  HISTORY = [];
  document.getElementById('chat').innerHTML = `<div class="msg msg-event">对话记录已清空，当前左侧动态 KV 状态保持不变。</div>`;
}

function esc(s) {
  return (s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

async function sendTurn(autonomousOnly) {
  const btn = document.getElementById('sendBtn');
  const kv = document.getElementById('kvBox').value;
  const eventMsg = document.getElementById('eventBox').value.trim();
  const userMsg = autonomousOnly ? '' : document.getElementById('userInput').value.trim();
  const mode = document.getElementById('decodeMode').value;
  const chat = document.getElementById('chat');

  if (eventMsg) {
    chat.innerHTML += `<div class="msg msg-event">⚡ ${esc(eventMsg)}</div>`;
  }
  if (userMsg) {
    chat.innerHTML += `<div class="msg msg-user">${esc(userMsg)}</div>`;
    document.getElementById('userInput').value = '';
  } else if (!eventMsg) {
    chat.innerHTML += `<div class="msg msg-event">🔄 触发 NPC 自主规划（无玩家发言）</div>`;
  }
  document.getElementById('eventBox').value = '';

  const loadingId = 'ld_' + Date.now();
  chat.innerHTML += `<div id="${loadingId}" class="msg msg-npc" style="color:#94a3b8">Mini-NPC-2B 思考中...</div>`;
  chat.scrollTop = chat.scrollHeight;
  btn.disabled = true;

  try {
    const res = await fetch('api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ kv, history: HISTORY, user_msg: userMsg, event_msg: eventMsg, mode })
    });
    const data = await res.json();
    const p = data.parsed;
    const actText = p.action || '无';
    const actClass = (actText === '无') ? 'pill-act none' : 'pill-act';
    const safeAct = actText.replace(/\\/g,'\\\\').replace(/'/g,"\\'");
    const fbHtml = (actText !== '无') ? `
      <div class="act-fb">
        <button class="btn-sm btn-ok" onclick="sendActionReceipt('${safeAct}', true)">✅ 反馈：动作执行成功并推进</button>
        <button class="btn-sm btn-err" onclick="sendActionReceipt('${safeAct}', false)">❌ 填入失败回执（可编辑原因后发送）</button>
      </div>` : '';
    const html = `
      <div class="meta-bar">
        <span class="${actClass}">&lt;action&gt; ${esc(actText)}</span>
        <span class="pill-state">${esc(p.state || '')}</span>
        <span class="pill-lat">${data.latency_s}s</span>
      </div>
      <div class="npc-say">${esc(p.say)}</div>
      <details>
        <summary>查看 &lt;reason&gt; 内心真实思考</summary>
        <pre>${esc(p.reason)}</pre>
      </details>
      ${fbHtml}
    `;
    document.getElementById(loadingId).innerHTML = html;
    HISTORY.push({ user: userMsg, event: eventMsg, say: p.say, action: p.action });
  } catch (e) {
    document.getElementById(loadingId).innerHTML = `<span style="color:#f87171">请求失败: ${esc(String(e))}</span>`;
  } finally {
    btn.disabled = false;
    chat.scrollTop = chat.scrollHeight;
  }
}

init();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split('?', 1)[0]
        if p in ('/', ''):
            body = HTML_PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif p.endswith('/api/presets'):
            self._send_json(PRESETS)
        else:
            self._send_json({'error': 'not found'}, 404)

    def do_POST(self):
        p = self.path.split('?', 1)[0]
        if p.endswith('/api/chat'):
            n = int(self.headers.get('Content-Length', '0'))
            data = json.loads(self.rfile.read(n).decode('utf-8'))
            res = run_infer(
                kv_text=data.get('kv', ''),
                history=data.get('history', []),
                user_msg=data.get('user_msg', ''),
                event_msg=data.get('event_msg', ''),
                mode=data.get('mode', 'natural'),
            )
            self._send_json(res)
        else:
            self._send_json({'error': 'not found'}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=9000)
    args = ap.parse_args()
    load_model()
    srv = ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
    print(f"Mini-NPC-2B (v30_open) sandbox listening on http://0.0.0.0:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
