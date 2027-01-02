# MiniNPC

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**开源端侧游戏 AI NPC 大模型：通用动态 KV 兼容、自主规划、动作回执重排与自然多轮对话（`Apache 2.0`）**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MiniNPC-1.0-2B](https://img.shields.io/badge/🤗%20最新%201.0-MiniNPC--1.0--2B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.0-2B)
[![MiniNPC-1.0-0.8B](https://img.shields.io/badge/🤗%20最新%201.0-MiniNPC--1.0--0.8B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B)
[![MiniNPC-1.0-Dataset](https://img.shields.io/badge/🤗%20开源数据集-MiniNPC--1.0--100K-blue)](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K)
[![MiniNPC-0.9-Planner](https://img.shields.io/badge/🤗%20上代%200.9-MiniNPC--0.9--Planner-yellow)](https://huggingface.co/collections/111evan09/mininpc-09-autonomous-planner-legacy-6b38793b3dccf60531030517)

> **Hugging Face 推荐合集**：[**[Latest] MiniNPC 1.0 — Open-KV Game AI**](https://huggingface.co/collections/111evan09/latest-mininpc-10-open-kv-game-ai-6b38793d75c9ae56624efebf)

---

## 1. 已发布模型与开源数据集

| 模型 / 数据集 | 版本定位 | 规模（BF16） | 对话协议 | 核心亮点 | 开源协议 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) | **1.0 旗舰主力** | 1.88B（3.8 GB） | 原生 **ChatML** | **4-Tag / 菜单忠实 / 纯闲聊全 100%**，5 种动态 KV（含 JSON），10 大题材，裁判 **4.672/5.0** | Apache 2.0 |
| [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) | **1.0 极致端侧** | 0.75B（1.5 GB） | 原生 **ChatML** | **99.8%** 四标签、**99.77%** 菜单忠实、**0%** 模板腔、裁判 **4.334/5.0**，适合手机与高并发 NPC | Apache 2.0 |
| [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) | **1.0 开源语料** | 99,999 训练 + 500 评测 | Open-KV + 四标签 | 10 大题材 × 8 类行为模式 × 5 种动态 KV + 5K 中文通用防遗忘语料 | CC-BY-4.0 |
| [MiniNPC-0.9-2B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) | 0.9 上代基线 | 1.88B | 结构化 KV | 固定字段自主规划基线（`17/18` PASS） | Apache 2.0 |
| [MiniNPC-0.9-0.8B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner) | 0.9 上代基线 | 0.75B | 结构化 KV | 固定字段自主规划基线（`11/18` PASS） | Apache 2.0 |

---

## 2. MiniNPC 1.0 全指标评测成绩（500 条零重叠留出评测集）

| 评测指标 | 原始 Qwen3.5-2B | **MiniNPC-1.0-0.8B** | **MiniNPC-1.0-2B** |
| :--- | :---: | :---: | :---: |
| **M1：四标签严格合规率**（`<reason><action><state><say>`） | 0.0% | **99.8% (499/500)** | **100.0% (500/500)** |
| **M1：`<state>` 结构字段完整率** | 0.0% | **99.8% (499/500)** | **100.0% (500/500)** |
| **M2：菜单忠实度（不造词）** | — | **99.77% (431/432)** | **100.0% (432/432)** |
| **M3：纯闲聊严格无行动** | — | **98.39% (61/62)** | **100.0% (62/62)** |
| **M3：机器人模板腔比例** | — | **0.0%** | **0.0%** |
| **M6：5 种动态 KV 兼容率**（方括号 / 手札 / 冒号 / JSON / 紧凑） | 0.0% | **98.9%–100.0%** | **100.0%** |
| **M7：Qwen4-35B 裁判综合分**（n=160，1–5 分制） | — | **4.334 / 5.0** | **4.672 / 5.0** |
| — 对话连贯性 / 活人自然度 | — | 4.569 / 4.456 | 4.894 / 4.744 |
| — 动作台词一致性 / 推理逻辑 | — | 4.194 / 4.119 | 4.537 / 4.513 |

---

## 3. 快速上手

```bash
pip install -r requirements.txt
python examples/quickstart.py --model 111evan09/MiniNPC-1.0-2B
```

### 端侧 GGUF 量化一键运行（`Q6_K` 实测性价比之王）
```bash
# 2B Q6_K（仅 1.48 GB，较 F16 压缩 59% 且实测零掉点）
ollama run hf.co/111evan09/MiniNPC-1.0-2B:Q6_K

# 0.8B Q6_K（仅 601 MB，较 F16 压缩 58% 且实测零掉点）
ollama run hf.co/111evan09/MiniNPC-1.0-0.8B:Q6_K
```

### 启动交互式 Web 沙盒（7 大题材预设 + 动作执行成功/失败回执闭环）
```bash
python demo/serve_sandbox.py --model 111evan09/MiniNPC-1.0-2B --port 9000
```

> **重要提示（ChatML 模板）**：推理时请直接以 `<|im_start|>assistant\n` 开头，**不要**自动注入空的 `<think>\n\n</think>\n\n` 标签。仓库内的 `examples/quickstart.py` 与 `demo/serve_sandbox.py` 均已正确处理。

---

## 4. 游戏引擎接入建议（坦诚边界）
- **推荐职责分工**：硬规则（倒计时死线算术、前置物品检查、权限校验、合法动作菜单过滤）由游戏引擎先算好并把准确进度写入 KV；模型专注负责角色内心的 `<reason>` 权衡、下一步 `<action>` 决策、回执动态重排与活人感 `<say>` 对话。
- **2B 与 0.8B 选型**：核心剧情主角 / 复杂多轮潜台词博弈推荐 **`MiniNPC-1.0-2B`**；普通城镇 NPC / 手机端 / 高并发场景推荐 **`MiniNPC-1.0-0.8B`**。

---

## 5. 仓库目录结构

```text
MiniNPC/
├── examples/
│   └── quickstart.py          # 极简 Transformers 推理与四标签解析示例
├── demo/
│   └── serve_sandbox.py       # 多题材 Web 交互沙盒（含系统日程 + 动作回执闭环）
├── scripts/
│   └── eval/
│       ├── eval_open_kv.py    # 500 条零重叠 M1-M6 硬指标 + LLM 裁判评测脚本
│       └── eval_tapg221.py    # 真实游戏正反序菜单 + 连续三步任务基准脚本
├── requirements.txt
├── README.md
└── README_zh.md
```

---

## 6. 演进路线图 *(按时间自下而上，最新置顶)*

- **MiniNPC 2.0（*下一代规划中*）— 视觉多模态游戏 AI NPC**：原生融合游戏画面感知（角色外观/战场态势/建造布局/HUD）与引擎动态 KV 状态（`MiniNPC-2.0-2B-Vision`）。
- **MiniNPC 1.0（`2027-01-02`，已发布 · 最新主推）— 通用动态 KV 与活人多轮对话版**：
  - [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B)（4-Tag / 菜单 / 纯闲聊全 `100%`，裁判 `4.672/5.0`）
  - [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B)（4-Tag `99.8%`，菜单 `99.77%`，裁判 `4.334/5.0`）
  - [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K)（`99,999` 条训练集 + `500` 条测试集，`CC-BY-4.0`）
- **MiniNPC 0.9（`2027-01-01`，上代基线）— 结构化自主规划基线版**：[`MiniNPC-0.9-2B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) 与 [`MiniNPC-0.9-0.8B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner)。
- **Experimental（`2026-12`，历史归档）**：早期 `119M` / `0.8B` 原型探索（`Mini-NPC-*-Experimental`）。

---

## 7. 开源协议
本项目代码与模型权重均采用 **Apache License 2.0** 协议，可自由用于独立游戏与商业项目。
