# MiniNPC

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

**Open-Source Edge Game AI NPC Models: Universal Dynamic KV, Autonomous Planning, Receipt-Driven Replanning & Natural Multi-Turn Dialogue (`Apache 2.0`)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF v2 2B](https://img.shields.io/badge/🤗%20Latest%20v2-Mini--NPC--2B--20270102-brightgreen)](https://huggingface.co/111evan09/MiniNPC-1.0-2B)
- **Edge 0.8B**: [111evan09/MiniNPC-1.0-0.8B](https://huggingface.co/111evan09/MiniNPC-1.0-0.8B) (99.8% 4-Tag, 99.77% Menu, 4.334/5.0 Judge)

> **Open v2 Training Dataset**: [111evan09/MiniNPC-1.0-Dataset-100K](https://huggingface.co/datasets/111evan09/MiniNPC-1.0-Dataset-100K) (99,999 train + 500 holdout test, CC-BY-4.0)
[![HF v1 2B](https://img.shields.io/badge/🤗%20v1-Mini--NPC--2B--20270101-yellow)](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner)
[![HF v1 0.8B](https://img.shields.io/badge/🤗%20v1-Mini--NPC--0.8B--20270101-orange)](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner)

---

## 1. Released Models

| Model | Edition | Params | Format | Key Highlights | License |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [**MiniNPC-1.0-2B**](https://huggingface.co/111evan09/MiniNPC-1.0-2B) | **v2 (Latest Recommended)** | 1.88B | Native **ChatML** | **100% 4-Tag / Menu / Pure-Chat**, 5 dynamic KV styles (incl. JSON+functions), 10 genres, **4.672/5.0** Judge | Apache 2.0 |
| `Mini-NPC-0.8B-20270102` | **v2 (In Training)** | 0.75B | Native **ChatML** | Same 100K universal open-KV dataset, ultra-lightweight edge tier (*releasing shortly*) | Apache 2.0 |
| [MiniNPC-0.9-2B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-2B-Planner) | v1 Planning Baseline | 1.88B | Structured KV | 17/18 planning gates PASS (`COMBINED 384/384`, `REFCHECK 576/576`) | Apache 2.0 |
| [MiniNPC-0.9-0.8B-Planner](https://huggingface.co/111evan09/MiniNPC-0.9-0.8B-Planner) | v1 Planning Baseline | 0.75B | Structured KV | 11/18 planning gates PASS (`Curfew 1920/1920`, `Failure Recall 64/64`) | Apache 2.0 |

---

## 2. v2 (`MiniNPC-1.0-2B`) Evaluation Results

| Metric (500 Zero-Overlap Holdout Samples) | Raw `Qwen3.5-2B` Base | **MiniNPC-1.0-2B (v2)** |
| :--- | :---: | :---: |
| **M1. Strict 4-Tag Parse Rate** (`<reason><action><state><say>`) | 0.0% (long `<think>` truncation) | **100.0% (500 / 500)** |
| **M1b. `<state>` 3-Field Completeness** (`计划/情绪/关系变化`) | 0.0% | **100.0% (500 / 500)** |
| **M2. Menu Faithfulness** (zero hallucinated actions) | 0.0% | **100.0% (432 / 432)** |
| **M2b. Action Conciseness** (avg chars) | — | **6.3 chars** |
| **M3. Pure-Chat Strict No-Action** (`<action>无</action>`) | 0.0% | **100.0% (62 / 62)** |
| **M3b. Robotic Template `<say>` Rate** | — | **0.0% (0 / 500)** |
| **M6. Cross-Format KV Compatibility** (5 KV styles incl. JSON+functions) | 0.0% | **100.0% / 100.0% across all 5** |
| **M7. LLM-as-a-Judge (1–5, Qwen4-35B, n=160)** | — | **4.672 / 5.0** (`Naturalness 4.744`, `Dialogue 4.894`, `Logic 4.513`, `Consistency 4.537`) |

---

## 3. Strengths & Honest Limitations

### Strengths of v2 (`20270102`)
- **Zero-Friction Game Engine Integration**: Supports arbitrary idiomatic KV formats (`[KV]`, `【手札】`, colon KV, compact KV, `JSON + function_call()`) with **100% menu faithfulness** and **6.3-char** concise `<action>`.
- **Truly Alive Multi-Turn Dialogue**: Natural in-character `<say>` across Three Kingdoms diplomacy, romance subtext, haggling, wasteland survival, and casual small talk (**0.0% robotic template rate**).
- **Autonomous Planning + Action Receipt Loop**: Handles system-driven daily scheduling, immediate replanning on failure receipts/events, and anti-spoofing against contradictory verbal claims.

### Current Limitations (2B Scale)
- Occasional minor ordering slips on fine-grained multi-step time windows (e.g., placing lunch slightly early when 6–7 daily tasks overlap).
- Occasional brief character-name prefix in `<say>` during extended casual chats.

---

## 4. Release Roadmap

1. **v1 (`20270101`, Released) — Structured Autonomous Planning Baseline**: `MiniNPC-0.9-2B-Planner` & `MiniNPC-0.9-0.8B-Planner`.
2. **v2 (`20270102`, Released / In Progress) — Universal Open-KV & Natural Multi-Turn Edition**:
   - `MiniNPC-1.0-2B` (**Live on Hugging Face**)
   - `Mini-NPC-0.8B-20270102` (*Currently training on the same 100K dataset*)
3. **v3 (*Planned Next*) — Vision-Enabled Multimodal Mini-NPC**: Native visual perception of game screenshots, scenes, and UI fused with structured engine KV state.

---

## 5. License
**Apache License 2.0** — free for indie and commercial games.
