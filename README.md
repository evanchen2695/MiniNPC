# MiniNPC

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

**Open-Source Edge Game AI NPC Models: Universal Dynamic KV, Autonomous Planning, Receipt-Driven Replanning & Natural Multi-Turn Dialogue (`Apache 2.0`)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MiniNPC-1.0-2B](https://img.shields.io/badge/🤗%20Latest%201.0-MiniNPC--1.0--2B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.0-2B)
[![MiniNPC-1.0-0.8B](https://img.shields.io/badge/🤗%20Latest%201.0-MiniNPC--1.0--0.8B-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B)
[![MiniNPC-1.0-Dataset](https://img.shields.io/badge/🤗%20Dataset-MiniNPC--1.0--100K-blue)](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K)
[![MiniNPC-0.9-Planner](https://img.shields.io/badge/🤗%20Legacy%200.9-MiniNPC--0.9--Planner-yellow)](https://huggingface.co/collections/111evan09/mininpc-09-autonomous-planner-legacy-6b38793b3dccf60531030517)

> **Recommended Collection on Hugging Face**: [**[Latest] MiniNPC 1.0 — Open-KV Game AI**](https://huggingface.co/collections/111evan09/latest-mininpc-10-open-kv-game-ai-6b38793d75c9ae56624efebf)

---

## 1. Released Models & Dataset

| Model / Dataset | Tier | Size (BF16) | Protocol | Highlights | License |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) | **1.0 Flagship** | 1.88B (3.8 GB) | Native **ChatML** | **100%** 4-Tag / Menu / Pure-Chat, 5 dynamic KV styles (incl. JSON), 10 genres, **4.672/5.0** Judge | Apache 2.0 |
| [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) | **1.0 Edge** | 0.75B (1.5 GB) | Native **ChatML** | **99.8%** 4-Tag, **99.77%** Menu, **0%** Robotic, **4.334/5.0** Judge — built for mobile / high-concurrency NPCs | Apache 2.0 |
| [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) | **1.0 Corpus** | 99,999 train + 500 test | Open-KV + 4-Tag | 10 genres × 8 behavioral modes × 5 KV formats + 5K general Chinese fluency subset | CC-BY-4.0 |
| [MiniNPC-0.9-2B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) | 0.9 Legacy | 1.88B | Structured KV | Fixed-schema autonomous planning baseline (`17/18` PASS) | Apache 2.0 |
| [MiniNPC-0.9-0.8B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner) | 0.9 Legacy | 0.75B | Structured KV | Fixed-schema autonomous planning baseline (`11/18` PASS) | Apache 2.0 |

---

## 2. MiniNPC 1.0 Benchmark Results (500 Zero-Overlap Holdout Samples)

| Metric | Raw Qwen3.5-2B | **MiniNPC-1.0-0.8B** | **MiniNPC-1.0-2B** |
| :--- | :---: | :---: | :---: |
| **M1: Strict 4-Tag Compliance** (`<reason><action><state><say>`) | 0.0% | **99.8% (499/500)** | **100.0% (500/500)** |
| **M1: `<state>` Structured Fields** | 0.0% | **99.8% (499/500)** | **100.0% (500/500)** |
| **M2: Action Menu Faithfulness** | — | **99.77% (431/432)** | **100.0% (432/432)** |
| **M3: Pure-Chat Strict No-Action** | — | **98.39% (61/62)** | **100.0% (62/62)** |
| **M3: Robotic Template `<say>` Rate** | — | **0.0%** | **0.0%** |
| **M6: All 5 KV Styles** (`[KV]`, `【手札】`, `k:v`, `JSON`, Compact) | 0.0% | **98.9%–100.0%** | **100.0%** |
| **M7: Qwen4-35B LLM-as-a-Judge** (n=160, 1–5 scale) | — | **4.334 / 5.0** | **4.672 / 5.0** |
| — Dialogue Coherence / Naturalness | — | 4.569 / 4.456 | 4.894 / 4.744 |
| — Action-Say Consistency / Reasoning Logic | — | 4.194 / 4.119 | 4.537 / 4.513 |

---

## 3. Quick Start

```bash
pip install -r requirements.txt
python examples/quickstart.py --model 111evan09/MiniNPC-1.0-2B
```

### Local Edge Inference via GGUF (`Q6_K` — Best Cost-Performance)
```bash
# 2B Q6_K (1.48 GB, 59% smaller than F16, zero accuracy drop)
ollama run hf.co/111evan09/MiniNPC-1.0-2B:Q6_K

# 0.8B Q6_K (601 MB, 58% smaller than F16, zero accuracy drop)
ollama run hf.co/111evan09/MiniNPC-1.0-0.8B:Q6_K
```

### Interactive Web Sandbox (7 Presets + Action Receipt Loop)
```bash
python demo/serve_sandbox.py --model 111evan09/MiniNPC-1.0-2B --port 9000
```

> **Important ChatML Note**: Always format prompts with direct ChatML (`<|im_start|>assistant\n`) without injecting empty `<think>\n\n</think>\n\n` blocks. Both `examples/quickstart.py` and `demo/serve_sandbox.py` handle this automatically.

---

## 4. Honest Game-Engine Integration Advice
- **Recommended Division of Labor**: Let your game engine validate hard rules (deadlines, item prerequisites, authority permissions, valid action menus) and pass exact progress counters in KV; let MiniNPC handle in-character reasoning, next-step selection, receipt-driven replanning, and natural multi-turn dialogue.
- **2B vs 0.8B**: Use **MiniNPC-1.0-2B** for main story / hero NPCs with complex multi-turn subtext, and **MiniNPC-1.0-0.8B** for town / background / mobile / high-concurrency NPCs.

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
- **MiniNPC 1.0 (`2027-01-02`, Released — Latest) — Universal Open-KV & Natural Multi-Turn Edition**:
  - [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) (`100%` 4-Tag / Menu / Pure-Chat, `4.672/5.0` Judge)
  - [**MiniNPC-1.0-0.8B**](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) (`99.8%` 4-Tag, `99.77%` Menu, `4.334/5.0` Judge)
  - [**MiniNPC-1.0-Dataset-100K**](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) (`99,999` train + `500` holdout test, `CC-BY-4.0`)
- **MiniNPC 0.9 (`2027-01-01`, Legacy) — Structured Autonomous Planning Baseline**: [`MiniNPC-0.9-2B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) & [`MiniNPC-0.9-0.8B-Planner`](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner).
- **Experimental (`2026-12`, Archived)**: Early `119M` / `0.8B` prototypes (`Mini-NPC-*-Experimental`).

---

## 7. License
Code and model weights are released under **Apache License 2.0** — free for indie and commercial games.
