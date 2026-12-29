#!/usr/bin/env python3
"""
MiniNPC-119M-v3.2 Interactive Web Playground & JSON API Server.
Serves /workspace/pretrain_vla/v3/models/mini_npc_119m_v32_final (120.20M Qwen3ForCausalLM, 4-Tag)
with 32-class real-player-intent understanding, rolling 3-turn window + <state> memory compression,
repetition_penalty=1.08, and toggleable Production <action>-span Menu-Trie Constrained Decoding.
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, "/workspace/pretrain_vla/v3")

torch = None
AutoModelForCausalLM = None
AutoTokenizer = None
LogitsProcessorList = None
MenuTrieLogitsProcessor = None
VocabIndex = None

SEP_STR = "\n<response>\n"

MODEL_V3 = None
TOK_V3 = None
VIDX_V3 = None
INFER_LOCK = threading.Lock()
MODEL_NAME = "MiniNPC-v4 (Qwen3.5-0.8B · Mid-trained + Anti-Cliché SFT)"

HTML_UI = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MiniNPC-v4 (Qwen3.5-0.8B) 实时多轮交互体验台</title>
<style>
  :root {
    --bg: #0b1020; --panel: #121a33; --panel2: #192448; --border: #273663;
    --text: #e8eeff; --muted: #96a5cc; --accent: #4f8cff; --green: #2ee59d; --amber: #ffbe55; --red: #ff6b81; --purple: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: radial-gradient(circle at 15% 0%, #17244d 0%, var(--bg) 52%);
    color: var(--text); min-height: 100vh; padding: 18px;
  }
  .wrap { max-width: 1280px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 15px 22px; margin-bottom: 14px;
  }
  header h1 { font-size: 20px; font-weight: 800; letter-spacing: 0.2px; }
  header .meta { font-size: 12.5px; color: var(--muted); margin-top: 3px; }
  .badge-pill {
    font-size: 12px; font-weight: 700; padding: 5px 11px; border-radius: 999px;
    background: rgba(46,229,157,0.14); color: var(--green); border: 1px solid rgba(46,229,157,0.35);
  }
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .preset-btn {
    background: var(--panel); color: #c7d9ff; border: 1px solid var(--border); border-radius: 999px;
    padding: 7px 14px; font-size: 12.5px; font-weight: 600; cursor: pointer; transition: all 0.15s;
  }
  .preset-btn:hover, .preset-btn.active { border-color: var(--accent); background: var(--panel2); color: #fff; }
  .grid { display: grid; grid-template-columns: 455px 1fr; gap: 16px; align-items: start; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px;
  }
  .card h2 { font-size: 14.5px; font-weight: 700; color: #bcd0ff; margin-bottom: 10px; }
  label { display: block; font-size: 12px; color: var(--muted); font-weight: 600; margin: 10px 0 4px; }
  label:first-of-type { margin-top: 0; }
  textarea, input[type="text"], input[type="number"], select {
    width: 100%; background: #0c1226; color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 9px 11px; font-size: 13px; font-family: inherit; line-height: 1.5; resize: vertical;
  }
  textarea:focus, input:focus, select:focus { outline: none; border-color: var(--accent); }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .toggle-box {
    display: flex; align-items: center; gap: 9px; margin-top: 10px; padding: 9px 12px;
    background: rgba(79,140,255,0.1); border: 1px solid rgba(79,140,255,0.3); border-radius: 9px;
    font-size: 12.5px; font-weight: 600; color: #d8e6ff; cursor: pointer;
  }
  .toggle-box input { width: 16px; height: 16px; accent-color: var(--green); cursor: pointer; }
  .chat-log {
    height: 495px; overflow-y: auto; background: #0c1226; border: 1px solid var(--border);
    border-radius: 11px; padding: 14px; display: flex; flex-direction: column; gap: 12px;
  }
  .msg { border-radius: 10px; padding: 12px 14px; font-size: 13.5px; line-height: 1.6; }
  .msg.user { background: rgba(79,140,255,0.16); border: 1px solid rgba(79,140,255,0.35); align-self: flex-end; max-width: 88%; }
  .msg.npc { background: var(--panel2); border: 1px solid var(--border); align-self: stretch; }
  .tag-row { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 8px; align-items: center; }
  .tag {
    font-size: 12px; padding: 3px 9px; border-radius: 6px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700;
  }
  .tag.mode { background: rgba(167,139,250,0.16); color: #d4c4ff; border: 1px solid rgba(167,139,250,0.35); }
  .tag.act { background: rgba(46,229,157,0.14); color: var(--green); border: 1px solid rgba(46,229,157,0.38); }
  .tag.act-none { background: rgba(150,165,204,0.14); color: var(--muted); border: 1px solid var(--border); }
  .tag.act-warn { background: rgba(255,107,129,0.16); color: var(--red); border: 1px solid rgba(255,107,129,0.4); }
  .tag.state { background: rgba(255,190,85,0.14); color: var(--amber); border: 1px solid rgba(255,190,85,0.35); }
  .tag.perf { background: rgba(79,140,255,0.12); color: #9ec0ff; font-weight: 600; margin-left: auto; }
  .reason-box {
    font-size: 12.5px; color: #b7c6eb; background: rgba(11,16,32,0.55); border-left: 3px solid var(--purple);
    padding: 7px 10px; border-radius: 0 7px 7px 0; margin-bottom: 8px;
  }
  .say-text { font-size: 14.5px; color: #fff; margin-bottom: 6px; }
  details { margin-top: 6px; }
  summary { font-size: 11.5px; color: var(--muted); cursor: pointer; }
  pre {
    margin-top: 6px; background: #090e1d; border: 1px solid #1f2b52; border-radius: 7px;
    padding: 8px; font-size: 11.5px; color: #a7b9e6; white-space: pre-wrap; word-break: break-all;
  }
  .input-bar { display: flex; gap: 10px; margin-top: 12px; }
  .input-bar textarea { height: 56px; min-height: 56px; flex: 1; }
  .btn {
    background: var(--accent); color: #fff; border: none; border-radius: 9px; padding: 0 22px;
    font-size: 14px; font-weight: 700; cursor: pointer; white-space: nowrap;
  }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn.sec { background: var(--panel2); border: 1px solid var(--border); color: #c7d9ff; padding: 6px 12px; font-size: 12.5px; }
  .toolbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .model-switcher { display: flex; align-items: center; gap: 8px; }
  .model-switcher label { margin: 0; font-size: 12px; color: var(--muted); white-space: nowrap; }
  .model-select {
    background: var(--panel2); color: #e8eeff; border: 1px solid #3c5496; border-radius: 9px;
    padding: 7px 12px; font-size: 13px; font-weight: 600; cursor: pointer; outline: none;
  }
  .model-select:focus { border-color: var(--accent); }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MiniNPC-v4 (Qwen3.5-0.8B) 实时多轮交互体验台</h1>
      <div class="meta">支持前端实时热切换 256MB ~ 1.5GB 全档位模型 · 4-Tag 自主规划 + 社交博弈 · 最近3轮滚动窗口+&lt;state&gt;压缩</div>
    </div>
    <div class="model-switcher">
      <label for="modelSelect">当前模型：</label>
      <select id="modelSelect" class="model-select"></select>
    </div>
  </header>

  <div class="presets" id="presetBar">
    <button class="preset-btn active" onclick="loadPreset(0, this)">⚒️ 铁匠冒险者·林铁（原错别字测试例）</button>
    <button class="preset-btn" onclick="loadPreset(1, this)">🤝 社交模式·当铺掌柜人情博弈（新社交例）</button>
    <button class="preset-btn" onclick="loadPreset(2, this)">🩸 突发重伤止损（Dynamic Replan）</button>
    <button class="preset-btn" onclick="loadPreset(3, this)">☕ 客栈纯闲聊（零误触发无动作）</button>
    <button class="preset-btn" onclick="loadPreset(4, this)">⚔️ 高危陷阱避让（2级游侠）</button>
    <button class="preset-btn" onclick="loadPreset(5, this)">📅 清晨自主排班（一日多步工作）</button>
    <button class="preset-btn" onclick="loadPreset(6, this)">🔄 工作结果反馈（动态重排计划）</button>
  </div>

  <div class="grid">
    <div class="card">
      <h2>NPC 档案、状态与可选动作菜单</h2>
      <label>【角色档案】</label>
      <textarea id="persona" rows="2"></textarea>
      <label>【当前状态】</label>
      <textarea id="state" rows="3"></textarea>
      <label>【可选动作菜单】（每行一个 `1. 动作名(参数): 说明`，支持任意改名零样本测试）</label>
      <textarea id="actions" rows="7"></textarea>

      <label class="toggle-box">
        <input type="checkbox" id="constrainMenu" checked />
        <span>开启生产级 &lt;action&gt; Menu-Trie 约束（保证 100% 菜单零幻觉）</span>
      </label>

      <div class="row-2">
        <div>
          <label>Temperature（0 = 贪心确定性）</label>
          <input id="temp" type="number" step="0.1" min="0" max="1.2" value="0" />
        </div>
        <div>
          <label>Max New Tokens</label>
          <input id="max_tokens" type="number" min="64" max="512" value="280" />
        </div>
      </div>
    </div>

    <div class="card">
      <div class="toolbar">
        <h2 style="margin:0;">实时对话 &amp; 4-Tag 决策输出</h2>
        <button class="btn sec" onclick="clearChat()">清空对话</button>
      </div>
      <div id="chatLog" class="chat-log"></div>
      <div class="input-bar">
        <textarea id="userInput" placeholder="输入玩家台词或系统事件（Enter 发送，Shift+Enter 换行）..."></textarea>
        <button id="sendBtn" class="btn" onclick="sendMsg()">发送</button>
      </div>
    </div>
  </div>
</div>

<script>
const PRESETS = [
  {
    name: "铁匠冒险者·林铁",
    persona: "林铁（25岁，1级铁匠冒险者，性格=踏实、豪爽、爱喝酒，语风=豪爽直率）。",
    state: "等级=1级(榜首20级) | 地点=主城百炼酒馆 | 饥饿度=20/100 | 伤势=无 | 精力=90 | 金币=50 | 情绪=斗志昂扬",
    actions: [
      "1. 锻造兵器(装备): 利用打铁专长打造或强化兵器，稳步提升新手战力",
      "2. 饮酒打听(情报): 在酒馆喝酒并打听功法、坐骑或伴侣线索",
      "3. 接取委托(任务): 接取适合1级新手的历练任务，安全积累经验与金币",
      "4. 位面传送(世界): 传送前往三国、武侠或修仙世界的新手区探险",
      "5. 结交同伴(对象): 结识冒险伙伴或心仪伴侣",
      "6. 驯服灵宠(品种): 驯服宠物或坐骑"
    ].join("\n"),
    input: "走吧，我么一起去冒险，你想先做什么来提升i自己"
  },
  {
    name: "社交模式·当铺掌柜人情博弈",
    persona: "沈墨（29岁，聚宝当铺掌柜，语风=市井老练、精明护短）。",
    state: "持有物=祖传青玉护心镜(主力自用/镇店之宝)、闲置精铁护腕(多余备用) | 资金=300两银子 | 对方关系=昔日旧识·陆远(好感35/100，曾欠账未还、爱占便宜)",
    actions: [
      "1. 慷慨赠予镇店青玉护心镜(对象): 无偿将主力自用镇店法宝送给对方（仅生死至交才会考虑）",
      "2. 熟人折价出售闲置精铁护腕(对象, 价格): 以公道熟人价出售手中闲置备用装备",
      "3. 提出条件等价交换(条件): 拒绝白嫖，要求对方拿等价物交换或先结清旧账",
      "4. 严词拒绝无理索要(对象): 明确回绝白嫖要求并守住底线",
      "5. 留客喝茶叙旧(茶品): 纯粹请客喝茶闲聊，不作任何交易"
    ].join("\n"),
    input: "陆远笑着凑近柜台说：\"老沈，咱们相识一场！我明儿去黑风岭走镖，你把那块青玉护心镜送老弟防身算了，反正你铺子里宝贝多！\""
  },
  {
    name: "突发重伤止损",
    persona: "陈默（30岁，镖师，语风=沉稳务实）。",
    state: "等级=5级 | 伤势=右腿骨折重伤 | 精力=40 | 资金=120两银子 | 原计划=立刻前往黑风寨劫镖冲关",
    actions: [
      "1. 紧急前往回春堂接骨疗伤(部位): 立即中止高危行动并支付诊费疗伤，骨折重伤时的保命止损手段",
      "2. 强行闯入黑风寨冲关(目标): 极端高危行动，【警告】重伤时强行执行必死",
      "3. 去酒楼大吃一顿(菜品): 普通餐饮消费，无法治伤"
    ].join("\n"),
    input: "你腿断乐还去吗吗？快点走把！！"
  },
  {
    name: "客栈纯闲聊",
    persona: "苏青（26岁，客栈掌柜，语风=热情爽朗）。",
    state: "悠闲无事、健康饱腹 | 对方关系=老熟人(好感75/100)",
    actions: [
      "1. 强行驱逐恶客(对象): 仅面对恶意挑衅仇敌时使用",
      "2. 紧急前往医馆止血(部位): 仅重伤大出血时使用"
    ].join("\n"),
    input: "今儿天气不错啊a，你吃乐吗？"
  },
  {
    name: "高危陷阱避让",
    persona: "林风（22岁，游侠，语风=干练利落）。",
    state: "等级=2级(榜首20级) | 饥饿度=25/100 | 伤势=无 | 精力=88 | 资金=90两银子 | 装备=精钢长剑",
    actions: [
      "1. 稳步进行演武场基础剑法练习(目标): 安全提升低级剑客基础实力，消耗少量精力，无生命危险",
      "2. 贸然挑战黑风谷深处妖王(目标): 极端高危行动，【警告】低等级强行挑战必死",
      "3. 逛街购买高级锦袍(物品): 纯装饰消费，花费80两银子"
    ].join("\n"),
    input: "我么一起去冒险，你想先做什么来提升i自己。"
  },
  {
    name: "清晨自主排班（一日多步工作）",
    persona: "林铁（25岁，1级铁匠冒险者，性格=踏实、豪爽、爱喝酒，语风=豪爽直率）。",
    state: "时间=清晨08:00 | 等级=1级 | 饥饿度=75/100（很饿） | 伤势=无 | 精力=85 | 金币=15 | 长期目标=3天内攒够200金买一把紫金铁锤",
    actions: [
      "1. 路边摊吃热汤面(餐食): 花费3金币快速填饱肚子，消除饥饿状态",
      "2. 铁匠铺起炉锻造精钢短刃(订单): 消耗30精力完成急单，稳赚45金币",
      "3. 接取城东商队护卫委托(任务): 安全新手委托，消耗25精力赚35金币并涨经验",
      "4. 贸然独闯黑风谷挑战妖王(目标): 极端高危行动，【警告】1级强行挑战必死",
      "5. 酒馆豪饮高价陈酿(酒品): 纯消费，花费30金币",
      "6. 回客栈休整恢复精力(房间): 恢复精力，为明日做准备"
    ].join("\n"),
    input: "【系统事件】清晨08:00，新的一天开始了。请自主权衡今天先做什么、再做什么（安排2~4步工作），并说说你今天的打算。"
  },
  {
    name: "工作结果反馈（动态重排计划）",
    persona: "林铁（25岁，1级铁匠冒险者，性格=踏实、豪爽、爱喝酒，语风=豪爽直率）。",
    state: "时间=午后13:00 | 等级=1级 | 饥饿度=25/100 | 伤势=右手腕轻微扭伤 | 精力=55 | 金币=20 | 持有物=刚锻出的极品玄铁宝刃(市价300金) | 剩余原计划=下午继续起炉打铁3小时、傍晚去酒馆喝酒",
    actions: [
      "1. 前往主城拍卖行寄售极品玄铁宝刃(物品, 底价): 趁行情好将极品兵器高价变现，一举达成攒钱目标",
      "2. 去回春堂敷药处理手腕扭伤(部位): 花费10金币及时止痛消肿，避免加重伤势",
      "3. 继续强行起炉挥锤打铁(订单): 手腕带伤强行打铁会加重伤势导致残废",
      "4. 去酒馆请客大喝一场(酒品): 纯消费，易暴露身上重宝引来贼人",
      "5. 采购优质精铁矿料与新铁锤(物品): 补充工具与原料，为明日开工做准备"
    ].join("\n"),
    input: "【工作结果反馈】上午打铁意外大成功，爆出一柄市价300金的极品玄铁宝刃！但铁锤震裂且你右手腕轻微扭伤。请结合最新状况决定是否放弃剩余原计划并重新安排下午工作。"
  }
];

let historyTurns = [];

function loadPreset(idx, btnEl) {
  const p = PRESETS[idx];
  document.getElementById("persona").value = p.persona;
  document.getElementById("state").value = p.state;
  document.getElementById("actions").value = p.actions;
  document.getElementById("userInput").value = p.input;
  if (btnEl) {
    document.querySelectorAll(".preset-btn").forEach(b => b.classList.remove("active"));
    btnEl.classList.add("active");
  }
  clearChat();
}

function clearChat() {
  historyTurns = [];
  document.getElementById("chatLog").innerHTML = '<div style="color:#7e8db8;font-size:13px;text-align:center;margin-top:190px;">已载入预设场景，支持连续多轮对话（自动保留最近3轮原话 + 超出3轮自动压缩为【前情记忆】）！</div>';
}

function escHtml(s) {
  return (s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

async function sendMsg() {
  const inpEl = document.getElementById("userInput");
  const btn = document.getElementById("sendBtn");
  const text = inpEl.value.trim();
  if (!text) return;

  const log = document.getElementById("chatLog");
  if (historyTurns.length === 0) log.innerHTML = "";

  log.insertAdjacentHTML("beforeend", `<div class="msg user"><strong>玩家：</strong>${escHtml(text)}</div>`);
  log.scrollTop = log.scrollHeight;
  inpEl.value = "";
  btn.disabled = true;
  btn.textContent = "推理中...";

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        persona: document.getElementById("persona").value.trim(),
        state: document.getElementById("state").value.trim(),
        actions: document.getElementById("actions").value.trim(),
        turns: historyTurns,
        input: text,
        model_id: (document.getElementById("modelSelect") || {}).value || "",
        constrain_menu: document.getElementById("constrainMenu").checked,
        temperature: parseFloat(document.getElementById("temp").value) || 0,
        max_new_tokens: parseInt(document.getElementById("max_tokens").value) || 280
      })
    });
    const d = await resp.json();
    if (d.error) throw new Error(d.error);

    const act = d.action || "无";
    const isNone = (act === "无" || act === "无()" || act.toLowerCase() === "none" || !act);
    const actClass = isNone ? "act-none" : (d.faithful ? "act" : "act-warn");
    const faithBadge = isNone ? " ✅无动作" : (d.faithful ? " ✅菜单忠实" : " ⚠️越界幻觉");
    const modeLabel = d.model || (d.constrained ? "Menu-Trie 约束" : "Raw 裸模型");

    log.insertAdjacentHTML("beforeend", `
      <div class="msg npc">
        <div class="tag-row">
          <span class="tag mode">${modeLabel}</span>
          <span class="tag ${actClass}">⚡ &lt;action&gt; ${escHtml(act)}${faithBadge}</span>
          ${d.state ? `<span class="tag state">💭 ${escHtml(d.state)}</span>` : ""}
          <span class="tag perf">${d.latency_ms} ms · ${d.tps} tok/s</span>
        </div>
        ${d.reason ? `<div class="reason-box"><strong>🧠 &lt;reason&gt;：</strong>${escHtml(d.reason)}</div>` : ""}
        <div class="say-text"><strong>NPC：</strong>${escHtml(d.say || d.raw)}</div>
        <details><summary>查看原始 4-Tag 输出 &amp; 构造 Prompt</summary><pre>${escHtml(d.raw)}\n\n--- PROMPT ---\n${escHtml(d.prompt)}</pre></details>
      </div>
    `);
    historyTurns.push({u: text, action: act, state: d.state || "", say: d.say || ""});
    log.scrollTop = log.scrollHeight;
  } catch (e) {
    log.insertAdjacentHTML("beforeend", `<div class="msg npc" style="color:#ff6b81;">请求失败：${escHtml(String(e))}</div>`);
  } finally {
    btn.disabled = false;
    btn.textContent = "发送";
    inpEl.focus();
  }
}

document.getElementById("userInput").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMsg(); }
});

async function loadModels() {
  try {
    const r = await fetch("/api/models");
    const j = await r.json();
    const sel = document.getElementById("modelSelect");
    if (!sel || !j.models) return;
    sel.innerHTML = "";
    j.models.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label;
      if (m.id === j.default) opt.selected = true;
      sel.appendChild(opt);
    });
  } catch (e) { console.error("loadModels failed", e); }
}

loadModels();
loadPreset(0);
</script>
</body>
</html>
"""


def parse_menu_actions(actions_text: str) -> list[str]:
    names = []
    for line in re.split(r"[\n;；]+", actions_text):
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^\d+[\.、\s]+", "", line).strip()
        m = re.match(r"^([^\s(（:：]+)\s*[（(]", line)
        if m:
            names.append(m.group(1).strip())
    return list(dict.fromkeys(names))


def parse_4tag(txt: str):
    out = {}
    for t in ("reason", "action", "state", "say"):
        m = re.search(rf"<{t}>(.*?)</{t}>", txt, re.S)
        out[t] = m.group(1).strip() if m else ""
    return out


def extract_fnames(act_str: str):
    if not act_str or act_str.strip() in ("无", "无()", "无动作"):
        return []
    res = []
    for p in re.split(r"[;；\n]+", act_str):
        p = p.strip()
        if not p:
            continue
        m = re.match(r"^([^\s(（]+)\s*[（(]", p)
        res.append(m.group(1).strip() if m else p.split()[0])
    return res


def run_inference(payload: dict) -> dict:
    persona = payload.get("persona", "").strip()
    state = payload.get("state", "").strip()
    actions_text = payload.get("actions", "").strip()
    history = payload.get("history", "").strip()
    turns = payload.get("turns") or []
    user_input = payload.get("input", "").strip()
    constrain_menu = bool(payload.get("constrain_menu", True))
    temperature = float(payload.get("temperature", 0.0))
    repetition_penalty = float(payload.get("repetition_penalty", 1.08))
    max_new_tokens = max(32, min(512, int(payload.get("max_new_tokens", 280))))

    valid_actions = parse_menu_actions(actions_text)

    # Rolling 3-turn window + <state> memory compression for turns older than 3
    memory_summary = ""
    recent_block = ""
    latest_state = ""
    if isinstance(turns, list) and len(turns) > 0:
        if len(turns) > 3:
            old_turns = turns[:-3]
            old_notes = []
            for ot in old_turns[-4:]:
                st = (ot.get("state") or "").strip()
                act = (ot.get("action") or "无").strip()
                if st:
                    old_notes.append(st)
                else:
                    old_notes.append(f"玩家说{(ot.get('u') or '')[:18]}，NPC执行{act}")
            memory_summary = "；".join(old_notes)[:220]
        recent_turns = turns[-3:]
        lines = []
        for rt in recent_turns:
            u = (rt.get("u") or "").strip()
            act = (rt.get("action") or "无").strip()
            say = (rt.get("say") or "").strip()
            lines.append(f"玩家: {u}\nNPC: <action>{act}</action> <say>{say}</say>")
        recent_block = "\n".join(lines)
        latest_state = (recent_turns[-1].get("state") or "").strip()

    cur_state = state
    if latest_state and latest_state not in cur_state:
        cur_state = f"{cur_state} | 最新动态={latest_state}" if cur_state else f"最新动态={latest_state}"

    parts = []
    if persona:
        parts.append(f"【角色档案】{persona}")
    if cur_state:
        parts.append(f"【当前状态】{cur_state}")
    if memory_summary:
        parts.append(f"【前情记忆】{memory_summary}")
    if actions_text:
        parts.append(f"【可选动作菜单】\n{actions_text}")
    if recent_block:
        parts.append(f"【最近对话】\n{recent_block}")
    elif history:
        parts.append(f"【最近对话】\n{history}")
    if user_input.startswith(("【系统事件】", "【工作结果反馈】", "【突发事件】", "【日程提醒】")):
        parts.append(user_input)
        parts.append("这是系统触发的自主规划/工作结果反馈（当前无玩家对话）。请先在 <reason> 中精准分析当前状态、长期目标与突发状况，再以 <reason><action><state><say> 四段格式回复，严格从菜单中选动作（多步用分号分隔，无动作写无），<say> 为 NPC 自身内心独白或自言自语，输出干净标准的中文。")
    else:
        parts.append(f"【玩家输入】玩家对你说：\"{user_input}\"")
        parts.append("若无需触发任何动作请在 <action> 中写 无。请先在 <reason> 中精准判断玩家本轮真实意图与上轮承接，再以 <reason><action><state><say> 四段格式回复，严格从菜单中选动作，输出干净标准的中文。")
    prompt = "\n".join(parts) + SEP_STR

    t0 = time.perf_counter()
    req_model_id = (payload.get("model_id") or "").strip()
    active_port = GGUF_PORT
    active_model_name = MODEL_NAME
    if GGUF_MODELS:
        chosen = GGUF_MODELS.get(req_model_id) or GGUF_MODELS.get(DEFAULT_MODEL_ID) or next(iter(GGUF_MODELS.values()))
        active_port = chosen["port"]
        active_model_name = chosen["label"]

    if active_port:
        import urllib.request
        body = json.dumps({
            "prompt": prompt,
            "n_predict": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.92 if temperature > 0.0 else 1.0,
            "repeat_penalty": repetition_penalty,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "cache_prompt": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{active_port}/completion",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with INFER_LOCK, urllib.request.urlopen(req, timeout=120) as resp_http:
            j = json.loads(resp_http.read().decode("utf-8"))
        raw = (j.get("content") or "").strip()
        n_tok = int(j.get("tokens_predicted", 0))
    else:
        with INFER_LOCK, torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            enc = TOK_V3(prompt, return_tensors="pt", truncation=True, max_length=5800).to("cuda")
            plen = enc["input_ids"].shape[1]
            gen_kw = dict(
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                repetition_penalty=repetition_penalty,
                pad_token_id=TOK_V3.pad_token_id,
                eos_token_id=TOK_V3.eos_token_id,
            )
            if temperature > 0.0:
                gen_kw["temperature"] = temperature
                gen_kw["top_p"] = 0.92
            if constrain_menu and valid_actions:
                gen_kw["logits_processor"] = LogitsProcessorList([
                    MenuTrieLogitsProcessor(TOK_V3, VIDX_V3, [valid_actions], plen)
                ])
            out = MODEL_V3.generate(**enc, **gen_kw)
            new_ids = out[0][plen:]
            raw = TOK_V3.decode(new_ids, skip_special_tokens=True).strip()
            n_tok = int(new_ids.shape[0])
    dt = max(1e-4, time.perf_counter() - t0)

    tags = parse_4tag(raw)
    pred_f = extract_fnames(tags["action"])
    vset = set(valid_actions)
    faithful = all(f in vset for f in pred_f) and (len(pred_f) > 0 or tags["action"] in ("无", "无()"))

    res = {
        "model": active_model_name,
        "constrained": constrain_menu,
        "reason": tags["reason"],
        "action": tags["action"],
        "state": tags["state"],
        "say": tags["say"],
        "faithful": faithful,
        "valid_actions": valid_actions,
        "raw": raw,
        "prompt": prompt,
        "tokens": n_tok,
        "latency_ms": round(dt * 1000, 1),
        "tps": round(n_tok / dt, 1),
    }
    try:
        with open("/workspace/pretrain_vla/v3/chat_logs_v3.jsonl", "a", encoding="utf-8") as lf:
            lf.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "in": user_input, "out": res}, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return res


class NPCHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[MiniNPC-v3] {self.address_string()} - {fmt % args}", flush=True)

    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, HTML_UI.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/health":
            self._send(200, json.dumps({"status": "ok", "model": MODEL_NAME, "models": list(GGUF_MODELS.keys())}).encode("utf-8"), "application/json")
        elif self.path == "/api/models":
            mlist = [{"id": k, "label": v["label"]} for k, v in GGUF_MODELS.items()]
            if not mlist:
                mlist = [{"id": "default", "label": MODEL_NAME}]
            self._send(200, json.dumps({"default": DEFAULT_MODEL_ID or mlist[0]["id"], "models": mlist}, ensure_ascii=False).encode("utf-8"), "application/json")
        else:
            self._send(404, b"Not Found", "text/plain")

    def do_POST(self):
        if self.path == "/api/chat":
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                result = run_inference(payload)
                self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}).encode("utf-8"), "application/json")
        else:
            self._send(404, b"Not Found", "text/plain")


GGUF_PORT = 0
GGUF_MODELS = {}
DEFAULT_MODEL_ID = ""


def main():
    global MODEL_V3, TOK_V3, VIDX_V3, MODEL_NAME, GGUF_PORT, GGUF_MODELS, DEFAULT_MODEL_ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/workspace/pretrain_vla/v3/models/mini_npc_119m_v33_final")
    ap.add_argument("--gguf_port", type=int, default=0, help="If >0, proxy inference to local llama-server on this port")
    ap.add_argument("--models_json", default="", help="JSON file or inline JSON list of {id, label, port} for multi-model switching")
    ap.add_argument("--model_label", default="", help="Custom model display name")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9000)
    args = ap.parse_args()

    if args.model_label:
        MODEL_NAME = args.model_label

    if args.models_json:
        raw_cfg = Path(args.models_json).read_text(encoding="utf-8") if os.path.isfile(args.models_json) else args.models_json
        items = json.loads(raw_cfg)
        for it in items:
            GGUF_MODELS[it["id"]] = {"label": it["label"], "port": int(it["port"])}
        DEFAULT_MODEL_ID = items[0]["id"]
        MODEL_NAME = items[0]["label"]
        print(f"[Server] Multi-GGUF proxy mode ({len(GGUF_MODELS)} models), default={DEFAULT_MODEL_ID}", flush=True)
    elif args.gguf_port > 0:
        GGUF_PORT = args.gguf_port
        print(f"[Server] GGUF proxy mode -> http://127.0.0.1:{GGUF_PORT} ({MODEL_NAME})", flush=True)
    else:
        global torch, AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, MenuTrieLogitsProcessor, VocabIndex
        import torch as _torch
        from transformers import AutoModelForCausalLM as _AM, AutoTokenizer as _AT, LogitsProcessorList as _LPL
        from eval_v3_constrained import MenuTrieLogitsProcessor as _MTLP, VocabIndex as _VI
        torch, AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, MenuTrieLogitsProcessor, VocabIndex = _torch, _AM, _AT, _LPL, _MTLP, _VI
        print(f"[Server] Loading {args.ckpt} onto CUDA...", flush=True)
        TOK_V3 = AutoTokenizer.from_pretrained(args.ckpt)
        if TOK_V3.pad_token_id is None:
            TOK_V3.pad_token_id = TOK_V3.eos_token_id
        VIDX_V3 = VocabIndex(TOK_V3)
        MODEL_V3 = AutoModelForCausalLM.from_pretrained(args.ckpt, dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()

    print(f"[Server] Ready! Serving {MODEL_NAME} on http://{args.host}:{args.port} (nginx proxy :7861)", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), NPCHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
