# MiniNPC

**主打游戏 NPC 智能规划、即时行为策略调整与自然交流的端侧超轻量大模型**  
**Ultra-Lightweight Edge LLM for Game NPC Autonomous Planning, Real-Time Strategy Replanning & Natural Dialogue (`256 MB` GGUF)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HuggingFace 0.8B](https://img.shields.io/badge/🤗%20Model-MiniNPC--0.8B--v4-yellow)](https://huggingface.co/111evan09/MiniNPC-0.8B-v4)
[![HuggingFace 119M](https://img.shields.io/badge/🤗%20Model-MiniNPC--119M--v4-yellow)](https://huggingface.co/111evan09/MiniNPC-119M-v4)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗%20Dataset-MiniNPC--v4--Dataset-green)](https://huggingface.co/datasets/111evan09/MiniNPC-v4-Dataset)

---

## 1. 项目定位与核心功能 / What MiniNPC Can Do

**MiniNPC** 专为**单机/手游/独立游戏的端侧本地推理**设计，无需云端 API 费用与网络延迟，单模型即可让游戏 NPC 具备“活人感”的自主决策与对话能力：

1. **每日工作智能规划（Autonomous Daily Scheduling）**
   - 根据角色档案、时间、精力、饥饿度、伤势、资金与长期目标，在清晨或空闲时段自主安排 **2~6 步连续可执行工作流**（用 `;` 分隔多步动作），并兼顾收益与安全边界。
2. **即时行为策略调整（Real-Time Dynamic Replanning）**
   - 当工作结果超预期、突发重伤、获得意外横财或被玩家中途打断时，**立刻评估风险并放弃不合理的剩余原计划**，动态切换至止损/变现/疗伤等最优新策略。
3. **自然角色交流与社交博弈（Natural Dialogue & Social Negotiation）**
   - 支持连续多轮对话（最近 3 轮原话 + 超出 3 轮自动 `<state>` 前情记忆压缩）、市井讨价还价、拒绝白嫖/人情权衡、高危陷阱避让、玩家错别字强鲁棒性，以及**纯闲聊 100% 零误触发动作**（`<action>无</action>`）。
   - 系统事件触发时，`<say>` 自动切换为角色**内心独白/自言自语**，不凭空对空气说“你好/客官”。
4. **游戏引擎可控的 4-Tag 结构化协议（Engine-Ready 4-Tag Protocol）**
   - 每次推理严格输出 `<reason>`（紧凑推理）、`<action>`（严格忠实于当前可选动作菜单，支持零样本改名）、`<state>`（状态更新）、`<say>`（角色台词）。
   - **离散指标档位控制**：好感度等数值变化严格输出离散档位（`无 / 小幅+1 / 中幅+2 / 大幅+3 / 小幅-1 / 中幅-2 / 大幅-3`），**100% 禁止大模型自行算数**，实际加减数值完全由游戏引擎/策划表掌控。
5. **极致端侧小模型压缩（Edge-Ready Compression）**
   - **MiniNPC-0.8B-v4**：经无损 BPE 词表剪枝（`248K → 47K`，`752M → 546M`）+ 领域 `imatrix` 量化，体积从 `1.50 GB` 压缩 **83% 至 `256.2 MB`**（`IQ3_M`）或 **`304.8 MB`**（`IQ4_XS-q4emb`，100% 菜单忠实），单流 `663–774 tok/s`。
   - **MiniNPC-119M-v4**：从零预训练的 `119M` 纯自研小模型（`Qwen3ForCausalLM`，`49K` 词表），同套 v4 数据续训，量化后可压至 **`< 80 MB`**，适配极低端设备。

---

## 2. 训练方法简介 / How We Trained MiniNPC

全流程训练、数据构造、词表剪枝、量化与评测代码均已在 **GitHub** 与 **HuggingFace** 同步开源，采用 **三阶段训练 + 权重融合 + 无损端侧压缩** 管线：

1. **Stage 1 — 领域退火（Domain Mid-training）**
   - 在 40K 中文 RPG 剧情与 NPC 角色语料（`data/midtrain.jsonl`）上进行 Packed-Sequence 退火训练，让基座模型充分适应游戏世界观与干净自然的中文口语风格。
2. **Stage 2 — 分段加权 4-Tag 统一去套话 SFT（Tag-Weighted Unified SFT）**
   - 在 47.6K 统一 SFT 数据（`data/sft_train.jsonl`）上训练，覆盖日常多步排班、工作结果动态重排、多轮社交博弈、陷阱避让、错别字闲聊与反套话改写。
   - **严格 Prompt 损失掩码**（`labels=-100`）：模型绝不学习玩家输入中的错别字与噪音。
   - **Tag 分段加权损失**：`<action>` `1.8x`、`<reason>` `1.3x`、`<say>` `1.3x`、`<state>` `1.0x`，确保指令忠实度与对话自然度兼得。
3. **Stage 3 — 双分支精调 + 权重空间融合（Dual Polish + Model Soup）**
   - 在 38.2K 高密度精调集（`data/sft_polish.jsonl`）上以不同学习率/随机种子训练互补分支，再做参数加权平均（`0.55 A + 0.45 B`），显著降低方差并拉高综合表现。
4. **Stage 4 — 无损 BPE 词表剪枝 + 领域 `imatrix` 量化**
   - 剔除中文/英文游戏场景完全用不到的多语种词表（`248,320 → 46,976`）并递归补齐 BPE Merge 闭包，**无需重训、100% 等价分词**，直接砍掉 ~200 MB Embedding 体积；再用 512 条分层 NPC 场景校准集计算 `imatrix` 量化至 3-bit / 4-bit GGUF。

---

## 3. 评测结果（`MiniNPC-0.8B-v4`，300 条场景基准 + 5 项 Live Probe）

| 档位 | 词表 / 参数 | 体积 | 单流速度 | 8 并发 | 格式率 | 菜单忠实 | 离散好感 | 禁算数 | 内心独白 | 多步规划 | Live Probes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 原版 | 248K / 752M | 1,500 MB | ~65 tok/s | — | 99.7% | 100.0% | 100% | 100% | 100% | 100% | 5/5 |
| 未剪枝 `IQ4_XS` | 248K / 752M | 486.4 MB | 610.8 tok/s | 1627 tok/s | 93.33% | 100.0% | 100% | 100% | 100.0% | 100% | 5/5 |
| 剪枝 `Q4_K_M` | 47K / 546M | 340.2 MB | **774.1 tok/s** | 1957 tok/s | 94.33% | 99.33% | 100% | 100% | 99.67% | 100% | 5/5 |
| 剪枝 `IQ4_XS` | 47K / 546M | 316.6 MB | 711.2 tok/s | 1971 tok/s | 93.67% | **100.0%** | 100% | 100% | **100.0%** | 100% | 5/5 |
| **剪枝 `IQ4_XS-q4emb`（零损推荐）** | **47K / 546M** | **304.8 MB** | 725.1 tok/s | **2029 tok/s** | 93.33% | **100.0%** | **100%** | **100%** | **100.0%** | **100%** | **5/5** |
| **剪枝 `IQ3_M`（最小端侧档）** | **47K / 546M** | **256.2 MB** | 663.1 tok/s | 1874 tok/s | **97.67%** | 99.0% | **100%** | **100%** | 99.67% | **100%** | **5/5** |

---

## 4. 目录结构 / Repository Structure

```text
MiniNPC/
├── demo/
│   └── serve_npc_v3.py              # 多模型实时切换 Web 交互体验台 & JSON API
├── scripts/
│   ├── train/
│   │   ├── run_midtrain_v4.py       # Stage 1: Packed-Sequence 领域退火
│   │   ├── run_sft_v3.py            # Stage 2/3: 分段加权 4-Tag SFT（严格输入掩码）
│   │   └── soup_v4.py               # Model Soup 权重融合工具
│   ├── data/
│   │   ├── build_v4_data.py         # v4 基础数据构造
│   │   ├── build_v41_dataset.py     # 平衡/闭环增强数据混合器
│   │   ├── rewrite_v4_discrete_buckets.py  # 离散好感档位改写器
│   │   ├── rewrite_iter3_concise_hard.py   # 精炼去套话改写器
│   │   └── synth_v41_closedloop_buckets.py # 自主排班与工作反馈重排数据合成
│   ├── quant/
│   │   ├── prune_vocab_v4.py        # 100% 无损 Post-SFT BPE 词表剪枝
│   │   ├── eval_gguf_v4.py          # GGUF 速度 + 300 条场景 + 5 项 Probe 全量评测
│   │   └── models_9000.example.json # 前端多模型切换配置示例
│   └── eval/
│       ├── eval_v4_scenarios.py     # 7 维度场景评测套件
│       ├── eval_v3_constrained.py   # 生产级 <action> Menu-Trie 约束解码
│       └── judge_v4_35b.py          # 大模型裁判评分脚本
├── requirements.txt
└── LICENSE
```

---

## 5. 快速开始 / Quick Start

### 方式一：本地运行 `256 MB` GGUF + Web 交互体验台

从 [`111evan09/MiniNPC-0.8B-v4`](https://huggingface.co/111evan09/MiniNPC-0.8B-v4) 下载任意 GGUF（如 `gguf/mini_npc_v4_pruned-IQ3_M.gguf`）：

```bash
# 1. 启动 llama-server
llama-server -m mini_npc_v4_pruned-IQ3_M.gguf --host 127.0.0.1 --port 9102 -ngl 99 -c 8192 -np 2

# 2. 启动 Web 体验台（GGUF 代理模式零 PyTorch 依赖，毫秒级启动）
python demo/serve_npc_v3.py --gguf_port 9102 --model_label "MiniNPC-0.8B-v4 IQ3_M (256MB)" --port 9000
```

多模型同屏热切换：
```bash
python demo/serve_npc_v3.py --models_json scripts/quant/models_9000.example.json --port 9000
```

### 方式二：复现完整训练与词表剪枝

```bash
# Stage 1: 领域退火
python scripts/train/run_midtrain_v4.py \
  --init_model <base_model> --data data/midtrain.jsonl --out_dir runs/stage1_midtrain

# Stage 2: 分段加权 4-Tag SFT
python scripts/train/run_sft_v3.py \
  --init_model runs/stage1_midtrain --train_data data/sft_train.jsonl \
  --run_dir runs/stage2_sft --max_len 2048 --epochs 2.0 --grad_ckpt

# Stage 3: Model Soup 权重融合
python scripts/train/soup_v4.py \
  --ckpts runs/polish_a/final runs/polish_b/final --weights 0.55 0.45 --out runs/final_soup

# Stage 4: 无损 BPE 词表剪枝
python scripts/quant/prune_vocab_v4.py --src runs/final_soup --dst runs/final_pruned
```

---

## License

- 代码、数据集（`MiniNPC-v4-Dataset`）与自研 `MiniNPC-119M-v4`：**Apache-2.0**
- `MiniNPC-0.8B-v4`：基于 `Qwen/Qwen3.5-0.8B` 微调，沿用 **Apache-2.0** 协议
