# MiniNPC

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**开源端侧游戏 AI NPC 大模型：通用动态 KV 兼容、反事实回执重排、多步前置状态机与自然多轮对话（`Apache 2.0`）**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MiniNPC-1.1-2B](https://img.shields.io/badge/🤗%20最新%201.1-MiniNPC--1.1--2B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.1-2B)
[![MiniNPC-1.1-0.8B](https://img.shields.io/badge/🤗%20最新%201.1-MiniNPC--1.1--0.8B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.1-0.8B)
[![MiniNPC-1.0-Dataset](https://img.shields.io/badge/🤗%20开源数据集-MiniNPC--1.0--100K-blue)](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K)
[![MiniNPC-1.0](https://img.shields.io/badge/🤗%20上代%201.0-MiniNPC--1.0-yellow)](https://huggingface.co/collections/111evan09/mininpc-10-open-kv-game-ai-6b38793d75c9ae56624efebf)

> **Hugging Face 推荐合集**：[**[Latest] MiniNPC 1.1 — Real-Game Open-KV AI**](https://huggingface.co/collections/111evan09/latest-mininpc-11-real-game-open-kv-ai-6b38bc5275c9ae5662578076)

---

## 1. 已发布模型与开源数据集

| 模型 / 数据集 | 版本定位 | 体积（BF16 / Q6_K） | 对话协议 | 核心亮点 | 开源协议 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [**MiniNPC-1.1-2B**](https://huggingface.co/111evan09/MiniNPC-1.1-2B) | **1.1 旗舰主力（最新）** | 3.6 GB / **1.48 GB** | 纯净 **ChatML** | `TAPG-221` 回执 **32/32**、规划 **8/8**、连续三步 **6/8**、串行 **0/32**；`eval_500` 全 **100%** + 裁判 **4.702/5.0** | Apache 2.0 |
| [**MiniNPC-1.1-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.1-0.8B) | **1.1 极致端侧（最新）** | 1.45 GB / **601 MB** | 纯净 **ChatML** | `TAPG-221` 回执 **30/32**、规划 **7/8**、串行 **0/32** — **601 MB 实测反超上代 1.0-2B**！ | Apache 2.0 |
| [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) | 1.0 上代版本 | 3.6 GB / 1.48 GB | 纯净 ChatML | Open-KV 基线（4-Tag / 菜单 / 纯闲聊全 `100%`，裁判 `4.672/5.0`） | Apache 2.0 |
| [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) | 1.0 上代版本 | 1.45 GB / 601 MB | 纯净 ChatML | Open-KV 端侧基线（4-Tag `99.8%`，裁判 `4.334/5.0`） | Apache 2.0 |
| [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) | 1.0 开源语料 | 99,999 训练 + 500 评测 | Open-KV + 四标签 | 10 大题材 × 8 类行为模式 × 5 种动态 KV + 5K 中文通用防遗忘语料 | CC-BY-4.0 |
| [MiniNPC-0.9-Planner](https://huggingface.co/collections/111evan09/mininpc-09-autonomous-planner-legacy-6b38793b3dccf60531030517) | 0.9 历史基线 | 2B / 0.8B | 结构化 KV | 固定字段自主规划基线 | Apache 2.0 |

---

## 2. 全指标对照：MiniNPC 1.0 vs MiniNPC 1.1

### 门禁一：零重叠留出评测集（`eval_500.jsonl`，500 条 + Qwen4-35B 裁判）

| 评测指标 | 1.0-0.8B | **1.1-0.8B** | 1.0-2B | **1.1-2B** |
| :--- | :---: | :---: | :---: | :---: |
| **M1：四标签严格合规率** | 99.8% | **99.6%** | 100.0% | **100.0%** |
| **M2：菜单忠实度（不造词）** | 99.77% | **99.77%** | 100.0% | **100.0%** |
| **M3：纯闲聊严格无行动** | 98.39% | **98.39%** | 100.0% | **100.0%** |
| **M3：机器人模板腔比例** | 0.0% | **0.0%** | 0.0% | **0.0%** |
| **M6：5 种动态 KV 兼容率** | 98.9%–100% | **98.9%–100%** | 100.0% | **100.0%** |
| **M7：Qwen4-35B 裁判综合分 (1–5)** | 4.334 | **4.348 (+0.014)** | 4.672 | **4.702 (+0.030)** |

### 门禁二：真实游戏压测基准（`TAPG-221`，`llama.cpp` 纯净 ChatML）

| 模型与精度 | 体积 | 回执响应 | 多步规划 | 连续三步通关 | 单步串行漏动作 ↓ | KV 事实忠实 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MiniNPC-1.0-2B (F16) | 3.60 GB | 28/32 | 6/8 | 3/8 | 1/32 | 4/4 |
| **MiniNPC-1.1-2B (F16)** | 3.60 GB | **32/32 (100%)** | **8/8 (100%)** | **6/8 (翻倍)** | **0/32 (清零)** | **4/4** |
| MiniNPC-1.0-2B (Q6_K) | 1.48 GB | 30/32 | 6/8 | 3/8 | 1/32 | 4/4 |
| **MiniNPC-1.1-2B (Q6_K)** | **1.48 GB** | **31/32** | **8/8 (100%)** | **5/8** | **0/32 (清零)** | **4/4** |
| MiniNPC-1.0-0.8B (F16) | 1.45 GB | 25/32 | 3/8 | 1/8 | 5/32 | 4/4 |
| **MiniNPC-1.1-0.8B (F16)** | 1.45 GB | **30/32 (+5)** | **7/8 (+4)** | **3/8 (3×)** | **0/32 (清零)** | **4/4** |
| MiniNPC-1.0-0.8B (Q6_K) | 601 MB | 26/32 | 4/8 | 1/8 | 4/32 | 4/4 |
| **MiniNPC-1.1-0.8B (Q6_K)** | **601 MB** | **29/32 (+3)** | **7/8 (+3)** | **2/8 (2×)** | **0/32 (清零)** | **4/4** |

---

## 3. 快速上手

```bash
pip install -r requirements.txt
python examples/quickstart.py --model 111evan09/MiniNPC-1.1-2B
```

### 端侧 GGUF 量化部署（`Q6_K` 实测性价比之王）
```bash
# 2B Q6_K（仅 1.48 GB，llama.cpp GPU 推理 ~420 tok/s）
huggingface-cli download 111evan09/MiniNPC-1.1-2B MiniNPC-1.1-2B-Q6_K.gguf --local-dir .
llama-server -m MiniNPC-1.1-2B-Q6_K.gguf --port 8080 -ngl 99

# 0.8B Q6_K（仅 601 MB，llama.cpp GPU 推理 ~425 tok/s）
huggingface-cli download 111evan09/MiniNPC-1.1-0.8B MiniNPC-1.1-0.8B-Q6_K.gguf --local-dir .
llama-server -m MiniNPC-1.1-0.8B-Q6_K.gguf --port 8080 -ngl 99
```

### 启动交互式 Web 沙盒（7 大题材预设 + 动作回执闭环）
```bash
python demo/serve_sandbox.py --model 111evan09/MiniNPC-1.1-2B --port 9000
```

> **重要提示（ChatML 模板）**：推理时请直接以 `<|im_start|>assistant\n` 开头，**不要**自动注入空的 `<think>\n\n</think>\n\n` 标签。Hugging Face 权重与 `Q6_K` GGUF 均已内置纯净 ChatML 模板。

---

## 4. 游戏引擎接入建议
- **推荐职责分工**：硬规则（背包锁、权限终审、合法动作菜单过滤）仍以游戏引擎为最终权威并写入 KV；模型专注负责角色内心的 `<reason>` 权衡、前置步进、回执动态重排与活人感 `<say>` 对话。
- **2B 与 0.8B 选型**：核心剧情主角 / 复杂连续三步博弈推荐 **`MiniNPC-1.1-2B`**（`1.48 GB` Q6_K）；普通城镇 NPC / 手机端 / 高并发场景推荐 **`MiniNPC-1.1-0.8B`**（`601 MB` Q6_K）。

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
- **MiniNPC 1.1（`2027-01-02`，已发布 · 最新主推）— 真实游戏反事实与状态机升级版**：
  - [**MiniNPC-1.1-2B**](https://huggingface.co/111evan09/MiniNPC-1.1-2B)（`TAPG-221` 回执 **32/32**、规划 **8/8**、连续三步 **6/8**、串行 **0/32**；`eval_500` 全 **100%** + 裁判 **4.702/5.0**）
  - [**MiniNPC-1.1-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.1-0.8B)（`TAPG-221` 回执 **30/32**、规划 **7/8**、串行 **0/32**；裁判 **4.348/5.0**；`Q6_K` 仅 `601 MB`）
- **MiniNPC 1.0（`2027-01-02`，已发布）— 通用动态 KV 与活人多轮对话版**：
  - [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B)、[**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) 与 [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K)（`99,999` 条训练 + `500` 条测试，`CC-BY-4.0`）。
- **MiniNPC 0.9（`2027-01-01`，历史基线）— 结构化自主规划基线版**：[`MiniNPC-0.9-2B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) 与 [`MiniNPC-0.9-0.8B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner)。
- **Experimental（`2026-12`，历史归档）**：早期 `119M` / `0.8B` 原型探索（`Mini-NPC-*-Experimental`）。

---

## 7. 开源协议
本项目代码与模型权重均采用 **Apache License 2.0** 协议，可自由用于独立游戏与商业项目。
