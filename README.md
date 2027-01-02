# MiniNPC

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

**Open-Source Edge Game AI NPC Models: Universal Dynamic KV, Counterfactual Receipt Replanning, Multi-Step State Machines & Natural Dialogue (`Apache 2.0`)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MiniNPC-1.0-2B](https://img.shields.io/badge/🤗%20Latest%201.0-MiniNPC--1.0--2B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.0-2B)
[![MiniNPC-1.0-0.8B](https://img.shields.io/badge/🤗%20Latest%201.0-MiniNPC--1.0--0.8B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B)
[![MiniNPC-1.0-Dataset](https://img.shields.io/badge/🤗%20Dataset-MiniNPC--1.0--100K-blue)](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K)
[![MiniNPC-0.9-Planner](https://img.shields.io/badge/🤗%20Legacy%200.9-MiniNPC--0.9--Planner-yellow)](https://huggingface.co/collections/111evan09/mininpc-09-autonomous-planner-legacy-6b38793b3dccf60531030517)

> **Recommended Collection on Hugging Face**: [**[Latest] MiniNPC 1.0 — Open-KV Game AI**](https://huggingface.co/collections/111evan09/latest-mininpc-10-open-kv-game-ai-6b38793d75c9ae56624efebf)

---

## 1. Released Models & Dataset

| Model / Dataset | Tier | Size (BF16 / Q6_K) | Protocol | Highlights | License |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) | **1.0 Flagship** | 3.6 GB / **1.48 GB** | Clean **ChatML** | `eval_500` **100%** 4-Tag/Menu/Pure-Chat & **4.702/5.0** Judge; `TAPG-221` **32/32** Receipt, **8/8** Plan, **6/8** 3-Step, **0/32** Leak | Apache 2.0 |
| [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) | **1.0 Edge** | 1.45 GB / **601 MB** | Clean **ChatML** | `eval_500` **100%** Menu/Pure-Chat & **4.423/5.0** Judge; `TAPG-221` **29/32** Receipt, **7/8** Plan, **5/8** 3-Step (Q6_K), **0/32** Leak | Apache 2.0 |
| [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) | **1.0 Corpus** | 99,999 train + 500 test | Open-KV + 4-Tag | 10 genres × 8 behavioral modes × 5 KV formats + 5K general Chinese fluency subset | CC-BY-4.0 |
| [MiniNPC-0.9-2B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) | 0.9 Legacy | 1.88B | Structured KV | Fixed-schema autonomous planning baseline (`17/18` PASS) | Apache 2.0 |
| [MiniNPC-0.9-0.8B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner) | 0.9 Legacy | 0.75B | Structured KV | Fixed-schema autonomous planning baseline (`11/18` PASS) | Apache 2.0 |

---

## 2. MiniNPC 1.0 Benchmark Results

### Gate 1: Zero-Overlap Holdout (`eval_500.jsonl`, 500 samples + Qwen4-35B Judge)

| Metric | Raw Qwen3.5-2B | **MiniNPC-1.0-0.8B** | **MiniNPC-1.0-2B** |
| :--- | :---: | :---: | :---: |
| **M1: Strict 4-Tag Compliance** (`<reason><action><state><say>`) | 0.0% | **99.6% (498/500)** | **100.0% (500/500)** |
| **M1: `<state>` Structured Fields** | 0.0% | **99.6% (498/500)** | **100.0% (500/500)** |
| **M2: Action Menu Faithfulness** | — | **100.0% (431/431)** | **100.0% (434/434)** |
| **M3: Pure-Chat Strict No-Action** | — | **100.0% (62/62)** | **100.0% (62/62)** |
| **M3: Robotic Template `<say>` Rate** | — | **0.0%** | **0.0%** |
| **M6: All 5 KV Styles** (`[KV]`, `【手札】`, `k:v`, `JSON`, Compact) | 0.0% | **98.9%–100.0%** | **100.0%** |
| **M7: Qwen4-35B LLM-as-a-Judge** (n=160, 1–5 scale) | — | **4.423 / 5.0** | **4.702 / 5.0** |
| — Dialogue Coherence / Naturalness | — | 4.619 / 4.594 | 4.906 / 4.763 |
| — Action-Say Consistency / Reasoning Logic | — | 4.338 / 4.144 | 4.594 / 4.544 |

### Gate 2: Real-Game Stress Test (`TAPG-221` via `llama.cpp`, Clean ChatML)

| Model & Quant | Size | Receipt Reaction | Multi-Step Plan | Continuous 3-Step | Single-Step Leak ↓ | KV Fact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiniNPC-1.0-2B (F16)** | 3.60 GB | **32/32 (100%)** | **8/8 (100%)** | **6/8** | **0/32 (0%)** | **4/4** |
| **MiniNPC-1.0-2B (Q6_K)** | **1.48 GB** | **31/32** | **8/8 (100%)** | **5/8** | **0/32 (0%)** | **4/4** |
| **MiniNPC-1.0-0.8B (F16)** | 1.45 GB | **29/32** | **7/8** | **4/8** | **0/32 (0%)** | **4/4** |
| **MiniNPC-1.0-0.8B (Q6_K)** | **601 MB** | **28/32** | **7/8** | **5/8** | **0/32 (0%)** | **4/4** |

---

## 3. Quick Start

```bash
pip install -r requirements.txt
python examples/quickstart.py --model 111evan09/MiniNPC-1.0-2B
```

### Local Edge Inference via GGUF (`Q6_K` — Best Cost-Performance)
```bash
# 2B Q6_K (1.48 GB, ~420 tok/s on GPU via llama.cpp)
huggingface-cli download 111evan09/MiniNPC-1.0-2B MiniNPC-1.0-2B-Q6_K.gguf --local-dir .
llama-server -m MiniNPC-1.0-2B-Q6_K.gguf --port 8080 -ngl 99

# 0.8B Q6_K (601 MB, ~425 tok/s on GPU via llama.cpp)
huggingface-cli download 111evan09/MiniNPC-1.0-0.8B MiniNPC-1.0-0.8B-Q6_K.gguf --local-dir .
llama-server -m MiniNPC-1.0-0.8B-Q6_K.gguf --port 8080 -ngl 99
```

### Interactive Web Sandbox (7 Presets + Action Receipt Loop)
```bash
python demo/serve_sandbox.py --model 111evan09/MiniNPC-1.0-2B --port 9000
```

> **Important ChatML Note**: Always format prompts with direct ChatML (`<|im_start|>assistant\n`) without injecting empty `<think>\n\n</think>\n\n` blocks. Both Hugging Face checkpoints and GGUFs have the clean ChatML template baked in.

---

## 4. Game-Engine Integration Advice
- **Recommended Division of Labor**: Let your game engine remain the source of truth for hard invariants (inventory locks, authority checks, dynamic menu filtering of already-completed actions) and pass exact progress counters in KV; let MiniNPC handle in-character reasoning, receipt-driven replanning, prerequisite stepping, and natural multi-turn dialogue.
- **2B vs 0.8B**: Use **MiniNPC-1.0-2B** (`1.48 GB` Q6_K) for flagship / story NPCs requiring deep multi-step continuity, and **MiniNPC-1.0-0.8B** (`601 MB` Q6_K) for mobile, town, or high-concurrency NPCs.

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
- **MiniNPC 1.0 (`2027-01-02`, Released — Latest) — Universal Open-KV, State-Machine & Natural Dialogue Edition**:
  - [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) (`eval_500` **100%** & **4.702/5.0** Judge; `TAPG-221` **32/32** receipt, **8/8** plan, **0/32** leak; `1.48 GB` Q6_K)
  - [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) (`eval_500` **100%** Menu/Pure-Chat & **4.423/5.0** Judge; `TAPG-221` **29/32** receipt, **7/8** plan, **5/8** 3-step Q6_K, **0/32** leak; `601 MB` Q6_K)
  - [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) (`99,999` train + `500` holdout test, `CC-BY-4.0`)
- **MiniNPC 0.9 (`2027-01-01`, Legacy) — Structured Autonomous Planning Baseline**: [`MiniNPC-0.9-2B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) & [`MiniNPC-0.9-0.8B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner).
- **Experimental (`2026-12`, Archived)**: Early `119M` / `0.8B` prototypes (`Mini-NPC-*-Experimental`).

---

## 7. License
Code and model weights are released under **Apache License 2.0** — free for indie and commercial games.
