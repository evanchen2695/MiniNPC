# MiniNPC

**Ultra-Lightweight Game NPC Decision, Autonomous Daily Scheduling & Social Negotiation LLMs**  
**超轻量游戏 NPC 自主排班、动态重排计划与多轮社交博弈大模型（256 MB 端侧可跑）**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HuggingFace 0.8B](https://img.shields.io/badge/🤗%20Model-MiniNPC--0.8B--v4-yellow)](https://huggingface.co/111evan09/MiniNPC-0.8B-v4)
[![HuggingFace 119M](https://img.shields.io/badge/🤗%20Model-MiniNPC--119M--v4-yellow)](https://huggingface.co/111evan09/MiniNPC-119M-v4)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗%20Dataset-MiniNPC--v4--Dataset-green)](https://huggingface.co/datasets/111evan09/MiniNPC-v4-Dataset)

---

## Highlights / 核心特性

- **Strict 4-Tag Decision Protocol (`<reason><action><state><say>`)**:
  - `<reason>`: Compact grounded reasoning (situation/intent → key state/constraint check → decision).
  - `<action>`: Strictly menu-faithful single-step or multi-step (`;`-separated) tool/action calls, or `无` for pure small talk (zero false triggers).
  - `<state>`: Game-engine-controllable **discrete affinity/metric buckets** (`好感变化=无 / 小幅+1 / 中幅+2 / 大幅+3 / 小幅-1 / 中幅-2 / 大幅-3`, zero LLM arithmetic leakage) + emotion + plan status.
  - `<say>`: Natural in-character Chinese dialogue (or inner monologue during autonomous system events), anti-cliché trained.
- **Autonomous Daily Scheduling & Dynamic Replanning**:
  - Plans 2–6 sequential daily tasks at morning wake-up (`【系统事件】`/`【日程提醒】`) balancing hunger, stamina, safety, and long-term goals.
  - Dynamically aborts/replans remaining schedule when work outcomes, windfalls, or injuries occur (`【工作结果反馈】`/`【突发事件】`).
- **Extreme Mobile/Edge Compression (`1.50 GB → 256.2 MB`, -83%)**:
  - **100% Lossless Post-SFT BPE Vocab Pruning** (`248,320 → 46,976` tokens, `752.4M → 546.2M` params, zero retraining required) + domain `imatrix` + `q4_0` embedding quantization.
  - Runs at **663–774 tok/s** single-stream (**1,874–2,029 tok/s** batch-8) on GPU via `llama.cpp` with **99%–100% menu faithfulness** and **100% discrete bucket compliance**.
- **Two Model Families**:
  - **MiniNPC-0.8B-v4** (`Qwen3.5-0.8B` Gated DeltaNet hybrid → pruned `546M` → `256 MB` GGUF)
  - **MiniNPC-119M-v4** (From-scratch `119M` `Qwen3ForCausalLM`, `49,152` vocab, ultra-tiny edge deployment)

---

## Benchmarks (`MiniNPC-0.8B-v4`, `v41_eval_300` + 5 Live Probes)

| Tier | Vocab / Params | File Size | Single-Stream | Batch-8 | Format | Menu Faithful | Discrete Bucket | Math-Free | Monologue | Multi-Step | Live Probes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 Full | 248K / 752M | 1,500 MB | ~65 tok/s | — | 99.7% | 100.0% | 100% | 100% | 100% | 100% | 5/5 |
| Unpruned `IQ4_XS` | 248K / 752M | 486.4 MB | 610.8 tok/s | 1627 tok/s | 93.33% | 100.0% | 100% | 100% | 100.0% | 100% | 5/5 |
| Pruned `Q4_K_M` | 47K / 546M | 340.2 MB | **774.1 tok/s** | 1957 tok/s | 94.33% | 99.33% | 100% | 100% | 99.67% | 100% | 5/5 |
| Pruned `IQ4_XS` | 47K / 546M | 316.6 MB | 711.2 tok/s | 1971 tok/s | 93.67% | **100.0%** | 100% | 100% | **100.0%** | 100% | 5/5 |
| **Pruned `IQ4_XS-q4emb` (Recommended)** | **47K / 546M** | **304.8 MB** | 725.1 tok/s | **2029 tok/s** | 93.33% | **100.0%** | **100%** | **100%** | **100.0%** | **100%** | **5/5** |
| **Pruned `IQ3_M` (Smallest)** | **47K / 546M** | **256.2 MB** | 663.1 tok/s | 1874 tok/s | **97.67%** | 99.0% | **100%** | **100%** | 99.67% | **100%** | **5/5** |

---

## Repository Structure / 目录结构

```text
MiniNPC/
├── demo/
│   └── serve_npc_v3.py              # Interactive multi-model Web Playground & JSON API
├── scripts/
│   ├── train/
│   │   ├── run_midtrain_v4.py       # Stage 1: Packed-sequence domain mid-training
│   │   ├── run_sft_v3.py            # Stage 2/3: Tag-weighted 4-Tag SFT (strict prompt masking)
│   │   └── soup_v4.py               # Weight-space Model Soup utility
│   ├── data/
│   │   ├── build_v4_data.py         # Base v4 dataset builder
│   │   ├── build_v41_dataset.py     # Balanced + closed-loop boosted SFT mixer
│   │   ├── rewrite_v4_discrete_buckets.py  # Discrete affinity bucket rewriter
│   │   ├── rewrite_iter3_concise_hard.py   # Concise anti-cliché rewriter
│   │   └── synth_v41_closedloop_buckets.py # Autonomous scheduling & replanning synthesizer
│   ├── quant/
│   │   ├── prune_vocab_v4.py        # 100% lossless post-SFT BPE vocabulary pruner
│   │   ├── eval_gguf_v4.py          # GGUF benchmark runner (speed + 300-row + 5 probes)
│   │   └── models_9000.example.json # Multi-model frontend switcher config example
│   └── eval/
│       ├── eval_v4_scenarios.py     # 7-dimension scenario evaluation suite
│       ├── eval_v3_constrained.py   # Production <action> Menu-Trie constrained decoding
│       └── judge_v4_35b.py          # LLM-as-a-Judge pairwise/rubric evaluator
├── requirements.txt
└── LICENSE
```

---

## Quick Start / 快速开始

### 1. Run GGUF with `llama.cpp` + Interactive Web Playground

Download any GGUF from [`111evan09/MiniNPC-0.8B-v4`](https://huggingface.co/111evan09/MiniNPC-0.8B-v4) (e.g., `gguf/mini_npc_v4_pruned-IQ3_M.gguf`, 256 MB):

```bash
# 1. Start llama-server
llama-server -m mini_npc_v4_pruned-IQ3_M.gguf --host 127.0.0.1 --port 9102 -ngl 99 -c 8192 -np 2

# 2. Launch the Interactive Web Playground (pure Python stdlib in GGUF proxy mode!)
python demo/serve_npc_v3.py --gguf_port 9102 --model_label "MiniNPC-0.8B-v4 IQ3_M (256MB)" --port 9000
```

Or serve multiple quantized tiers simultaneously with a live frontend dropdown switcher:
```bash
python demo/serve_npc_v3.py --models_json scripts/quant/models_9000.example.json --port 9000
```

### 2. Training Pipeline (3-Stage)

```bash
# Stage 1: Domain Mid-training (Annealing)
python scripts/train/run_midtrain_v4.py \
  --init_model <base_model> --data data/midtrain.jsonl --out_dir runs/stage1_midtrain

# Stage 2: Tag-Weighted 4-Tag Unified SFT
python scripts/train/run_sft_v3.py \
  --init_model runs/stage1_midtrain --train_data data/sft_train.jsonl \
  --run_dir runs/stage2_sft --max_len 2048 --epochs 2.0 --grad_ckpt

# Stage 3: Dual Polish + Model Soup
python scripts/train/soup_v4.py \
  --ckpts runs/polish_a/final runs/polish_b/final --weights 0.55 0.45 --out runs/final_soup
```

### 3. Lossless Post-SFT BPE Vocab Pruning

```bash
python scripts/quant/prune_vocab_v4.py \
  --src runs/final_soup --dst runs/final_pruned
```

---

## License

- Code, Dataset (`MiniNPC-v4-Dataset`), and `MiniNPC-119M-v4`: **Apache-2.0**.
- `MiniNPC-0.8B-v4`: Derived from `Qwen/Qwen3.5-0.8B`, licensed under **Apache-2.0**.
