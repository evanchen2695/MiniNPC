# MiniNPC

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**开源端侧游戏 AI NPC 大模型：通用动态 KV 兼容、自主规划、动作回执重排与自然多轮对话（`Apache 2.0`）**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF v2 2B](https://img.shields.io/badge/🤗%20最新%20v2-Mini--NPC--2B--20270102-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.0-2B)
- **Edge 0.8B**: [111evan09/MiniNPC-1.0-0.8B](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) (99.8% 4-Tag, 99.77% Menu, 4.334/5.0 Judge)

> **配套 v2 开源训练集**：[111evan09/MiniNPC-1.0-Dataset-100K](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K)（99,999 条训练集 + 500 条零重叠测试集，CC-BY-4.0）
[![HF v1 2B](https://img.shields.io/badge/🤗%20v1-Mini--NPC--2B--20270101-yellow)](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner)
[![HF v1 0.8B](https://img.shields.io/badge/🤗%20v1-Mini--NPC--0.8B--20270101-orange)](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner)

---

## 1. 已发布模型一览

| 模型名称 | 版本定位 | 参数量 | 对话格式 | 核心亮点 | 协议 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) | **v2 最新推荐版** | 1.88B | 原生 **ChatML** | **4-Tag / 菜单忠实 / 纯闲聊全 100%**，5 种动态 KV（含 JSON+函数），10 大题材，裁判 **4.672/5.0** | Apache 2.0 |
| `Mini-NPC-0.8B-20270102` | **v2 训练中** | 0.75B | 原生 **ChatML** | 同源 10 万条通用动态 KV 数据，超轻量端侧档位（*即将发布*） | Apache 2.0 |
| [MiniNPC-0.9-2B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) | v1 自主规划基线 | 1.88B | 结构化 KV | 18 项门禁 **17/18 PASS**（`COMBINED 384/384`、`REFCHECK 576/576`） | Apache 2.0 |
| [MiniNPC-0.9-0.8B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner) | v1 自主规划基线 | 0.75B | 结构化 KV | 18 项门禁 **11/18 PASS**（`按时就寝 1920/1920`、`失败回忆 64/64`） | Apache 2.0 |

---

## 2. v2（`MiniNPC-1.0-2B`）全指标评测成绩

| 核心评测指标（500 条零重叠盲测集） | 原始 `Qwen3.5-2B` 底座 | **MiniNPC-1.0-2B (v2)** |
| :--- | :---: | :---: |
| **M1. 4-Tag 严格解析率** (`<reason><action><state><say>`) | 0.0%（英文 `<think>` 超长截断） | **100.0% (500 / 500)** |
| **M1b. `<state>` 三字段完整率** (`计划/情绪/关系变化`) | 0.0% | **100.0% (500 / 500)** |
| **M2. 菜单忠实度（零幻觉动作）** | 0.0% | **100.0% (432 / 432)** |
| **M2b. 动作精简度（平均字符数）** | — | **6.3 字** |
| **M3. 纯闲聊严格无行动率** (`<action>无</action>`) | 0.0% | **100.0% (62 / 62)** |
| **M3b. 机器人模板腔比例** | — | **0.0% (0 / 500)** |
| **M6. 五种动态 KV 跨格式兼容**（含 JSON + 函数式指令） | 0.0% | **全 5 种 100.0% / 100.0%** |
| **M7. Qwen4-35B 裁判盲测 4 维均分（1~5分，n=160）** | — | **4.672 / 5.0**（活人感 `4.744` / 多轮承接 `4.894` / 推理 `4.513` / 言行一致 `4.537`） |

---

## 3. 优势与当前局限（坦诚说明）

### v2（`20270102`）核心优势
- **极强游戏引擎兼容性**：原生适配 `[KV]`、`【手札】`、冒号 KV、紧凑 KV、`JSON + 函数式指令` 五种输入风格，`<action>` 平均仅 **6.3 字**且 **100%** 忠于输入菜单。
- **真正活人感多轮对话**：彻底消灭 v1 机器人模板腔（`0.0%`），在三国外交、恋爱傲娇、商战杀价、末日求生与纯闲聊场景中自然贴合人设与潜台词。
- **完整规划-回执-互动闭环**：支持系统驱动个人日常排程、收到动作失败/突发事件回执后即时止损重排，以及随时插入玩家多轮自由对话。

### 2B 体量下的小瑕疵
- 面对 6~7 步重叠时间窗的复杂日常排程时，偶发细粒度状态先后顺序小偏差（如把午饭排得略早）。
- 少数长闲聊回合 `<say>` 偶发带角色名前缀。

---

## 4. 接下来的发布计划（Roadmap）

1. **v1（`20270101`，已发布）— 结构化自主规划基线版**：`MiniNPC-0.9-2B-Planner` 与 `MiniNPC-0.9-0.8B-Planner`。
2. **v2（`20270102`，已发布 / 训练中）— 通用动态 KV 与自然多轮对话版**：
   - `MiniNPC-1.0-2B`（**已上线 Hugging Face**）
   - `Mini-NPC-0.8B-20270102`（*正在基于同源 10 万条数据训练，完成后立即发布*）
3. **v3（*下一阶段规划*）— 带视觉感知的多模态 Mini-NPC**：结合游戏画面/场景/UI 视觉理解与引擎结构化 KV 共同决策。

---

## 5. 开源协议
本项目代码与全部模型权重均采用 **Apache License 2.0** 协议，可自由用于独立游戏与商业项目。
