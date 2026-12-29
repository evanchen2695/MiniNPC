# MiniNPC

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**主打游戏 NPC 智能规划、即时行为策略调整与自然交流的端侧超轻量大模型（`256 MB` GGUF）**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HuggingFace 0.8B](https://img.shields.io/badge/🤗%20Model-MiniNPC--0.8B--v4-yellow)](https://huggingface.co/111evan09/MiniNPC-0.8B-v4)
[![HuggingFace 119M](https://img.shields.io/badge/🤗%20Model-MiniNPC--119M--v4-yellow)](https://huggingface.co/111evan09/MiniNPC-119M-v4)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗%20Dataset-MiniNPC--v4--Dataset-green)](https://huggingface.co/datasets/111evan09/MiniNPC-v4-Dataset)

---

## 1. 核心功能

**MiniNPC** 专为**手游 / 单机 / 独立游戏的端侧本地推理**设计，无需云端 API 费用与网络延迟，单模型即可让游戏 NPC 具备真实可信的自主决策与交流能力：

1. **每日工作智能规划**：结合角色档案、时间、精力、饥饿度、伤势、资金与长期目标，在清晨或空闲时段自主安排 **2~6 步连续可执行工作流**（用 `;` 分隔多步动作）。
2. **即时行为策略调整**：遇到工作爆极品、突发重伤、意外横财或玩家中途打断时，**立刻放弃不合理的剩余原计划**，动态切换至止损/变现/疗伤等最优新策略。
3. **自然角色交流与社交博弈**：支持多轮滚动记忆（最近 3 轮原话 + 超出 3 轮 `<state>` 压缩）、市井讨价还价、拒绝白嫖、高危陷阱避让、玩家错别字强鲁棒性，以及**纯闲聊 100% 零误触发动作**（`<action>无</action>`）；系统事件下自动切换角色**内心独白**。
4. **游戏引擎可控的 4-Tag 协议（`<reason><action><state><say>`）**：好感度等指标严格输出**离散档位**（`无 / 小幅+1 / 中幅+2 / 大幅+3 / 小幅-1 / 中幅-2 / 大幅-3`），100% 禁止大模型乱算数，实际数值增减完全由游戏引擎掌控。
5. **极致端侧压缩**：
   - **MiniNPC-0.8B-v4**：无损 BPE 词表剪枝（`248K → 47K`，`752M → 546M`）+ 领域 `imatrix` 量化，`1.50 GB` 压缩 **83% 至 `256.2 MB`**（`IQ3_M`）或 **`304.8 MB`**（`IQ4_XS-q4emb`，100% 菜单忠实）。
   - **MiniNPC-119M-v4**：从零预训练的 `119M` 纯自研小模型，量化后 `< 80 MB`，适配极低端设备。

---

## 2. 训练方法简介

全部训练、数据、无损剪枝、量化与评测代码均已在 **GitHub** 与 **HuggingFace** 同步开源：

1. **Stage 1（领域退火 Mid-training）**：40K 中文 RPG/NPC 语料 Packed-Sequence 退火。
2. **Stage 2（分段加权 4-Tag 统一去套话 SFT）**：47.6K 统一 SFT 数据，严格 Prompt 损失掩码防学错别字，`<action> 1.8x / <reason> 1.3x / <say> 1.3x / <state> 1.0x` 分段加权。
3. **Stage 3（双分支精调 + Model Soup）**：38.2K 高密度精调 + 参数空间融合（`0.55 A + 0.45 B`）。
4. **Stage 4（无损 BPE 词表剪枝 + 领域 `imatrix` 量化）**：递归补齐 BPE Merge 闭包的零重训词表剪枝 + 512 条分层 NPC 场景校准集 `imatrix` 量化。

---

## 3. 评测结果（`MiniNPC-0.8B-v4`，`v41_eval_300` + 5 项 Live Probe）

| 档位 | 词表 / 参数 | 体积 | 单流速度 | 8 并发 | 格式率 | 菜单忠实 | 离散好感 | 禁算数 | 内心独白 | 多步规划 | Live Probes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 原版 | 248K / 752M | 1,500 MB | ~65 tok/s | — | 99.7% | 100.0% | 100% | 100% | 100% | 100% | 5/5 |
| 未剪枝 `IQ4_XS` | 248K / 752M | 486.4 MB | 610.8 tok/s | 1627 tok/s | 93.33% | 100.0% | 100% | 100% | 100.0% | 100% | 5/5 |
| 剪枝 `Q4_K_M` | 47K / 546M | 340.2 MB | **774.1 tok/s** | 1957 tok/s | 94.33% | 99.33% | 100% | 100% | 99.67% | 100% | 5/5 |
| 剪枝 `IQ4_XS` | 47K / 546M | 316.6 MB | 711.2 tok/s | 1971 tok/s | 93.67% | **100.0%** | 100% | 100% | **100.0%** | 100% | 5/5 |
| **剪枝 `IQ4_XS-q4emb`（零损推荐）** | **47K / 546M** | **304.8 MB** | 725.1 tok/s | **2029 tok/s** | 93.33% | **100.0%** | **100%** | **100%** | **100.0%** | **100%** | **5/5** |
| **剪枝 `IQ3_M`（最小端侧档）** | **47K / 546M** | **256.2 MB** | 663.1 tok/s | 1874 tok/s | **97.67%** | 99.0% | **100%** | **100%** | 99.67% | **100%** | **5/5** |

---

## 4. 快速开始

```bash
# 1. 启动 llama-server
llama-server -m mini_npc_v4_pruned-IQ3_M.gguf --host 127.0.0.1 --port 9102 -ngl 99 -c 8192 -np 2

# 2. 启动 Web 交互体验台
python demo/serve_npc_v3.py --gguf_port 9102 --model_label "MiniNPC-0.8B-v4 IQ3_M (256MB)" --port 9000
```

完整目录结构与训练复现命令请参考 [README.md](README.md)。
