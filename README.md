# MiniNPC

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

**Open-Source Edge Game AI NPC Models: Universal Dynamic KV, Counterfactual Receipt Replanning, Multi-Step State Machines & Natural Dialogue (`Apache 2.0`)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MiniNPC-1.1-2B](https://img.shields.io/badge/🤗%20Latest%201.1-MiniNPC--1.1--2B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.1-2B)
[![MiniNPC-1.1-0.8B](https://img.shields.io/badge/🤗%20Latest%201.1-MiniNPC--1.1--0.8B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.1-0.8B)
[![MiniNPC-1.0-Dataset](https://img.shields.io/badge/🤗%20Dataset-MiniNPC--1.0--100K-blue)](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K)
[![MiniNPC-1.0](https://img.shields.io/badge/🤗%20Previous%201.0-MiniNPC--1.0-yellow)](https://huggingface.co/collections/111evan09/mininpc-10-open-kv-game-ai-6b38793d75c9ae56624efebf)

> **Recommended Collection on Hugging Face**: [**[Latest] MiniNPC 1.1 — Real-Game Open-KV AI**](https://huggingface.co/collections/111evan09/latest-mininpc-11-real-game-open-kv-ai-6b38bc5275c9ae5662578076)

---

## 1. Released Models & Dataset

| Model / Dataset | Tier | Size (BF16 / Q6_K) | Protocol | Highlights | License |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [**MiniNPC-1.1-2B**](https://huggingface.co/111evan09/MiniNPC-1.1-2B) | **1.1 Flagship (Latest)** | 3.6 GB / **1.48 GB** | Clean **ChatML** | `TAPG-221` **32/32** Receipt, **8/8** Plan, **6/8** 3-Step, **0/32** Leak; `eval_500` **100%** & **4.702/5.0** Judge | Apache 2.0 |
| [**MiniNPC-1.1-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.1-0.8B) | **1.1 Edge (Latest)** | 1.45 GB / **601 MB** | Clean **ChatML** | `TAPG-221` **30/32** Receipt, **7/8** Plan, **0/32** Leak — **surpasses MiniNPC-1.0-2B** in `601 MB`! | Apache 2.0 |
| [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) | 1.0 Previous | 3.6 GB / 1.48 GB | Clean ChatML | Open-KV baseline (`100%` 4-Tag/Menu/Pure-Chat, `4.672/5.0` Judge) | Apache 2.0 |
| [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) | 1.0 Previous | 1.45 GB / 601 MB | Clean ChatML | Open-KV edge baseline (`99.8%` 4-Tag, `4.334/5.0` Judge) | Apache 2.0 |
| [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) | 1.0 Corpus | 99,999 train + 500 test | Open-KV + 4-Tag | 10 genres × 8 behavioral modes × 5 KV formats + 5K general Chinese fluency subset | CC-BY-4.0 |
| [MiniNPC-0.9-Planner](https://huggingface.co/collections/111evan09/mininpc-09-autonomous-planner-legacy-6b38793b3dccf60531030517) | 0.9 Legacy | 2B / 0.8B | Structured KV | Fixed-schema autonomous planning baseline | Apache 2.0 |

---

## 2. Benchmark Scorecard: MiniNPC 1.0 vs MiniNPC 1.1

### Gate 1: Zero-Overlap Holdout (`eval_500.jsonl`, 500 samples + Qwen4-35B Judge)

| Metric | 1.0-0.8B | **1.1-0.8B** | 1.0-2B | **1.1-2B** |
| :--- | :---: | :---: | :---: | :---: |
| **M1: Strict 4-Tag Compliance** | 99.8% | **99.6%** | 100.0% | **100.0%** |
| **M2: Action Menu Faithfulness** | 99.77% | **99.77%** | 100.0% | **100.0%** |
| **M3: Pure-Chat Strict `none`** | 98.39% | **98.39%** | 100.0% | **100.0%** |
| **M3: Robotic Template `<say>` Rate** | 0.0% | **0.0%** | 0.0% | **0.0%** |
| **M6: 5-Style Open-KV Stability** | 98.9%–100% | **98.9%–100%** | 100.0% | **100.0%** |
| **M7: Qwen4-35B Judge Mean (1–5)** | 4.334 | **4.348 (+0.014)** | 4.672 | **4.702 (+0.030)** |

### Gate 2: Real-Game Stress Test (`TAPG-221` via `llama.cpp`, Clean ChatML)

| Model & Quant | Size | Receipt Reaction | Multi-Step Plan | Continuous 3-Step | Single-Step Leak ↓ | KV Fact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MiniNPC-1.0-2B (F16) | 3.60 GB | 28/32 | 6/8 | 3/8 | 1/32 | 4/4 |
| **MiniNPC-1.1-2B (F16)** | 3.60 GB | **32/32 (100%)** | **8/8 (100%)** | **6/8 (2×)** | **0/32 (0%)** | **4/4** |
| MiniNPC-1.0-2B (Q6_K) | 1.48 GB | 30/32 | 6/8 | 3/8 | 1/32 | 4/4 |
| **MiniNPC-1.1-2B (Q6_K)** | **1.48 GB** | **31/32** | **8/8 (100%)** | **5/8** | **0/32 (0%)** | **4/4** |
| MiniNPC-1.0-0.8B (F16) | 1.45 GB | 25/32 | 3/8 | 1/8 | 5/32 | 4/4 |
| **MiniNPC-1.1-0.8B (F16)** | 1.45 GB | **30/32 (+5)** | **7/8 (+4)** | **3/8 (3×)** | **0/32 (0%)** | **4/4** |
| MiniNPC-1.0-0.8B (Q6_K) | 601 MB | 26/32 | 4/8 | 1/8 | 4/32 | 4/4 |
| **MiniNPC-1.1-0.8B (Q6_K)** | **601 MB** | **29/32 (+3)** | **7/8 (+3)** | **2/8 (2×)** | **0/32 (0%)** | **4/4** |

---

## 3. Quick Start

```bash
pip install -r requirements.txt
python examples/quickstart.py --model 111evan09/MiniNPC-1.1-2B
```

### Local Edge Inference via GGUF (`Q6_K` — Best Cost-Performance)
```bash
# 2B Q6_K (1.48 GB, ~420 tok/s on GPU via llama.cpp)
huggingface-cli download 111evan09/MiniNPC-1.1-2B MiniNPC-1.1-2B-Q6_K.gguf --local-dir .
llama-server -m MiniNPC-1.1-2B-Q6_K.gguf --port 8080 -ngl 99

# 0.8B Q6_K (601 MB, ~425 tok/s on GPU via llama.cpp)
huggingface-cli download 111evan09/MiniNPC-1.1-0.8B MiniNPC-1.1-0.8B-Q6_K.gguf --local-dir .
llama-server -m MiniNPC-1.1-0.8B-Q6_K.gguf --port 8080 -ngl 99
```

### Interactive Web Sandbox (7 Presets + Action Receipt Loop)
```bash
python demo/serve_sandbox.py --model 111evan09/MiniNPC-1.1-2B --port 9000
```

> **Important ChatML Note**: Always format prompts with direct ChatML (`<|im_start|>assistant\n`) without injecting empty `<think>\n\n</think>\n\n` blocks. Both Hugging Face checkpoints and GGUFs have the clean ChatML template baked in.

---

## 4. Game-Engine Integration Advice
- **Recommended Division of Labor**: Let your game engine remain the source of truth for hard invariants (inventory locks, authority checks, valid action menus) and pass exact state counters in KV; let MiniNPC handle in-character reasoning, receipt-driven replanning, prerequisite stepping, and natural multi-turn dialogue.
- **2B vs 0.8B**: Use **MiniNPC-1.1-2B** (`1.48 GB` Q6_K) for flagship / story NPCs requiring deep multi-step continuity, and **MiniNPC-1.1-0.8B** (`601 MB` Q6_K) for mobile, town, or high-concurrency NPCs.

---

## 5. Repository Structure

```text
MiniNPC/
├── examples/
│   └── quickstart.py          # Minimal Transformers inference & 4-tag parser
├── demo/
│   └── serve_sandbox.py       # Interactive multi-genre Web Sandbox with receipt loop
├── scripts/
│   └── eval/
│       ├── eval_open_kv.py    # 500-sample M1-M6 + LLM-as-a-Judge evaluator
│       └── eval_tapg221.py    # Real-game menu-order & continuous 3-step benchmark
├── requirements.txt
├── README.md
└── README_zh.md
```

---

## 6. Release Roadmap *(Newest on Top)*

- **MiniNPC 2.0 (*Planned Next*) — Vision-Enabled Multimodal Game AI**: Native visual perception of game screenshots, character appearance, battlefields & HUD fused with structured engine KV state (`MiniNPC-2.0-2B-Vision`).
- **MiniNPC 1.1 (`2027-01-02`, Released — Latest) — Real-Game Counterfactual & State-Machine Upgrade**:
  - [**MiniNPC-1.1-2B**](https://huggingface.co/111evan09/MiniNPC-1.1-2B) (`TAPG-221` **32/32** receipt, **8/8** plan, **6/8** 3-step, **0/32** leak; `eval_500` **100%** & **4.702/5.0** Judge; `1.48 GB` Q6_K)
  - [**MiniNPC-1.1-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.1-0.8B) (`TAPG-221` **30/32** receipt, **7/8** plan, **0/32** leak; `4.348/5.0` Judge; `601 MB` Q6_K)
- **MiniNPC 1.0 (`2027-01-02`, Released) — Universal Open-KV & Natural Multi-Turn Edition**:
  - [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B), [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B), and [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) (`99,999` train + `500` test, `CC-BY-4.0`).
- **MiniNPC 0.9 (`2027-01-01`, Legacy) — Structured Autonomous Planning Baseline**: [`MiniNPC-0.9-2B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) & [`MiniNPC-0.9-0.8B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner).
- **Experimental (`2026-12`, Archived)**: Early `119M` / `0.8B` prototypes (`Mini-NPC-*-Experimental`).

---

## 7. License
Code and model weights are released under **Apache License 2.0** — free for indie and commercial games.
