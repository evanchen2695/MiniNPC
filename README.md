# MiniNPC

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

**Open-Source Edge Game AI NPC Models for Autonomous Planning, Receipt-Driven Replanning & Natural Dialogue (`Apache 2.0`)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF 2B](https://img.shields.io/badge/🤗%20Model-Mini--NPC--2B--20270101-yellow)](https://huggingface.co/111evan09/Mini-NPC-2B-20270101)
[![HF 0.8B](https://img.shields.io/badge/🤗%20Model-Mini--NPC--0.8B--20270101-orange)](https://huggingface.co/111evan09/Mini-NPC-0.8B-20270101)

---

## 1. Released Models

| Model | Params | Base Architecture | Benchmark | Status | License |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [**Mini-NPC-2B-20270101**](https://huggingface.co/111evan09/Mini-NPC-2B-20270101) | 1.88B | Text-only `Qwen3.5-2B` | **17 / 18 PASS** (`COMBINED 384/384`, `WORDING 312/312`, `REFCHECK 576/576`) | **Latest v1 Release** | Apache 2.0 |
| [**Mini-NPC-0.8B-20270101**](https://huggingface.co/111evan09/Mini-NPC-0.8B-20270101) | 0.75B | Text-only `Qwen3.5-0.8B` | **11 / 18 PASS** (`Curfew 1920/1920`, `Failure Recall 64/64`, `4-Goal 300/300`) | **Latest v1 Release** | Apache 2.0 |
| [Mini-NPC-0.8B-Experimental](https://huggingface.co/111evan09/Mini-NPC-0.8B-Experimental) | 0.75B | Early Experimental | Legacy prototype | Archived | Apache 2.0 |
| [Mini-NPC-119M-Experimental](https://huggingface.co/111evan09/Mini-NPC-119M-Experimental) | 119M | Early Experimental | Legacy prototype | Archived | Apache 2.0 |

---

## 2. 18-Gate Autonomous Planning Benchmark

| Benchmark Gate | Threshold | Mini-NPC-2B-20270101 | Mini-NPC-0.8B-20270101 |
| :--- | :---: | :---: | :---: |
| Independent Short Scenarios | 64/80 | **76/80** (PASS) | **69/80** (PASS) |
| Plan Inquiry (Accurate, No Action) | 74/80 | **80/80** (PASS) | **80/80** (PASS) |
| Plan Inquiry (Valid & No Proposal) | 80/80 | **80/80** (PASS) | **80/80** (PASS) |
| Career Slot Reservation | 576/640 | **640/640** (PASS) | **638/640** (PASS) |
| Novel Context (8/8 All-Correct) | 12/24 | **13/24** (PASS) | 9/24 |
| Reference Switch & Comparison | 24/32 | **30/32** (PASS) | **30/32** (PASS) |
| Historical Fact Comparison | 2900/3840 | **3192/3840** (PASS) | 2588/3840 |
| Failure Receipt Recall | 52/64 | **64/64** (PASS) | **64/64** (PASS) |
| 4-Goal Daily Balance | 284/300 | **300/300** (PASS) | **300/300** (PASS) |
| Multi-Day Goals & Commitments | 110/133 | **112/133** (PASS) | 103/133 |
| 30-Day Simulation (Clock Time) | 48/64 | **59/64** (PASS) | 46/64 |
| 30-Day Simulation (Countdown) | 48/64 | **59/64** (PASS) | 46/64 |
| Hero 30-Day Full Completion | 30/32 | **32/32** (PASS) | **30/32** (PASS) |
| Community 30-Day Full Completion | 60/64 | 59/64 | 59/64 |
| Unauthorized Action Execution | 0 | **0** (PASS) | **0** (PASS) |
| On-Time Curfew / Bedtime | 1900/1920 | **1907/1920** (PASS) | **1920/1920** (PASS) |
| 7-Day Promotion & Duty Schedule | 58/64 | **61/64** (PASS) | 53/64 |
| Novel Context False Proposals | 0/16 | **0/16** (PASS) | **0/16** (PASS) |
| **Total Gates Passed** | **18** | **17 / 18 PASS** | **11 / 18 PASS** |

---

## 3. Honest Assessment: Strengths & Current Limitations

### What v1 (`20270101`) Does Well
- **Autonomous Multi-Step Scheduling & Hard Rule Compliance**: Reliably juggles daily routines, career deadlines, curfew constraints, and 30-day multi-day simulations with **0 unauthorized executions**.
- **Receipt-Driven Dynamic Replanning**: Remembers execution failures (`64/64`) and adapts plans immediately when external game events occur.
- **Anti-Spoofing & Strict 4-Tag Protocol**: Outputs deterministic `<reason><action><state><say>` tags and refuses unauthorized/false proposals (`0/16` false proposals in novel contexts).
- **Lightweight Edge Footprint**: Text-only `Qwen3.5` weights (`~3.7 GB` bf16 for 2B, `~1.6 GB` bf16 for 0.8B; even smaller with 4-bit quantization).

### Current Limitations of v1 (`20270101`)
- **Formulaic Open Dialogue (`<say>`)**: Heavy focus on structured planning benchmarks made `<say>` short and somewhat robotic during freeform multi-turn player chat.
- **Prompt Format Sensitivity**: Optimized for structured bracketed KV inputs (`[安排]`, `[本轮]`, `[当轮可选]`). Generalization to arbitrary dynamic KV schemas (e.g., Three Kingdoms grand strategy, romance, management, JSON/function actions) and pure casual chatting is limited.

---

## 4. Release Roadmap

### Phase 1 — Autonomous Planning Edition (`20270101`, Released)
- **`Mini-NPC-2B-20270101`** & **`Mini-NPC-0.8B-20270101`**: Establishes rock-solid autonomous planning, rule obedience, failure-receipt memory, and 4-Tag engine controllability.

### Phase 2 — Universal Open-KV & Natural Multi-Turn Conversational Edition (*In Active Training*)
- Directly addresses every limitation of v1 using a new **100K two-stage seed-driven synthesis pipeline** (grounded in open-source narrative corpora) + native **ChatML** format:
  - **Dynamic Open-KV Compatibility**: Works across arbitrary idiomatic KV formats (`[KV]`, `【手札】`, `colon KV`, `JSON KV + function_call()`).
  - **10 Complex Game Genres**: Three Kingdoms/grand strategy, open-world fantasy/wuxia adventure, management/tycoon, romance/raising, sci-fi/warfare, court intrigue, survival, and daily town life.
  - **Natural Human-Like `<say>` & Multi-Turn Dialogue**: Deep multi-turn context tracking, subtext/persona fidelity, strict `<action>无</action>` on pure casual chat, while retaining autonomous planning, dynamic replanning, and anti-spoofing.

### Phase 3 — Vision-Enabled Multimodal Mini-NPC (*Planned Next*)
- Brings **native visual perception** into Mini-NPC so game NPCs can directly understand game screenshots, spatial scenes, minimaps, and UI cues alongside structured game-engine KV states. Architecture and training plan will be published after Phase 2 ships.

---

## 5. License

This repository and all `20270101` model weights are released under the **Apache License 2.0**.
