# MiniNPC

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

**Ultra-Lightweight Edge LLMs for Game NPC Autonomous Planning, Real-Time Strategy Replanning & Natural Dialogue (`256 MB` GGUF)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HuggingFace 0.8B](https://img.shields.io/badge/🤗%20Model-MiniNPC--0.8B--v4-yellow)](https://huggingface.co/111evan09/MiniNPC-0.8B-v4)
[![HuggingFace 119M](https://img.shields.io/badge/🤗%20Model-MiniNPC--119M--v4-yellow)](https://huggingface.co/111evan09/MiniNPC-119M-v4)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗%20Dataset-MiniNPC--v4--Dataset-green)](https://huggingface.co/datasets/111evan09/MiniNPC-v4-Dataset)

---

## 1. Core Capabilities

**MiniNPC** is purpose-built for **on-device / edge local inference** in mobile, indie, and single-player games—zero cloud API latency or cost, giving every NPC believable agency, adaptability, and personality:

1. **Autonomous Daily Work Scheduling**
   - Plans **2–6 sequential executable actions** (`;`-separated) at wake-up or idle intervals by jointly reasoning over persona, time, stamina, hunger, injury, funds, and long-term goals.
2. **Real-Time Strategy Replanning**
   - Immediately evaluates unexpected work outcomes, windfalls, sudden injuries, or player interruptions, **aborting unsafe/outdated plans** and dynamically switching to optimal damage-control, monetization, or recovery actions.
3. **Natural Dialogue & Multi-Turn Social Negotiation**
   - Supports rolling multi-turn memory (last 3 raw turns + automatic `<state>` summary compression), haggling, refusing freeloaders, high-risk trap avoidance, player typo robustness, and **zero false-trigger actions on pure small talk** (`<action>无</action>`).
   - Automatically switches `<say>` to **in-character inner monologue** during autonomous system events (never awkwardly greeting thin air).
4. **Game-Engine-Controllable 4-Tag Protocol (`<reason><action><state><say>`)**
   - Strictly separates compact reasoning (`<reason>`), menu-faithful tool/action calls (`<action>`, supporting zero-shot renamed menus), structured state updates (`<state>`), and character dialogue (`<say>`).
   - **Discrete Metric/Affinity Buckets**: Outputs strictly bounded buckets (`无 / 小幅+1 / 中幅+2 / 大幅+3 / 小幅-1 / 中幅-2 / 大幅-3`) with **100% zero LLM arithmetic leakage**, leaving exact numerical deltas fully under game designer / engine control.
5. **Extreme Edge Compression (`1.50 GB → 256.2 MB`, -83%)**
   - **MiniNPC-0.8B-v4**: Lossless Post-SFT BPE Vocabulary Pruning (`248,320 → 46,976` tokens, `752.4M → 546.2M` params) + domain `imatrix` quantization → **`256.2 MB`** (`IQ3_M`) or **`304.8 MB`** (`IQ4_XS-q4emb`, 100% menu faithful), running at **663–774 tok/s** single-stream.
   - **MiniNPC-119M-v4**: From-scratch `119M` `Qwen3ForCausalLM` (`49K` vocab) trained on the same v4 pipeline, targeting **`< 80 MB`** quantized for ultra-low-end edge devices.

---

## 2. Training Pipeline

All training, data synthesis/rewriting, lossless vocab pruning, quantization, evaluation, and interactive demo scripts are open-sourced on both **GitHub** and **HuggingFace**:

1. **Stage 1 — Domain Mid-training (Annealing)**: Packed-sequence domain adaptation on 40K Chinese RPG/NPC narrative & dialogue blocks (`data/midtrain.jsonl`).
2. **Stage 2 — Tag-Weighted Unified Anti-Cliché SFT**: Trained on 47.6K curated 4-Tag examples (`data/sft_train.jsonl`) covering daily scheduling, dynamic replanning, social negotiation, trap avoidance, and typo-robust small talk. Uses **strict prompt loss masking** (`labels=-100`, never learning user typos) and balanced tag loss weights (`<action>` 1.8x, `<reason>` 1.3x, `<say>` 1.3x, `<state>` 1.0x).
3. **Stage 3 — Dual Polish + Model Soup**: Two complementary refinement runs on 38.2K high-density polish samples (`data/sft_polish.jsonl`), merged in weight space (`0.55 A + 0.45 B`).
4. **Stage 4 — Lossless BPE Vocab Pruning + Domain `imatrix` Quantization**: Prunes unused multilingual tokens (`248K → 47K`) with recursive BPE merge closure (zero retraining, 100% identical tokenization on target corpora), followed by 512-sample stratified NPC `imatrix` quantization to 3-bit / 4-bit GGUF.

---

## 3. Benchmarks (`MiniNPC-0.8B-v4`, `v41_eval_300` + 5 Live Probes)

| Tier | Vocab / Params | File Size | Single-Stream | Batch-8 | Format | Menu Faithful | Discrete Bucket | Math-Free | Monologue | Multi-Step | Live Probes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 Full | 248K / 752M | 1,500 MB | ~65 tok/s | — | 99.7% | 100.0% | 100% | 100% | 100% | 100% | 5/5 |
| Unpruned `IQ4_XS` | 248K / 752M | 486.4 MB | 610.8 tok/s | 1627 tok/s | 93.33% | 100.0% | 100% | 100% | 100.0% | 100% | 5/5 |
| Pruned `Q4_K_M` | 47K / 546M | 340.2 MB | **774.1 tok/s** | 1957 tok/s | 94.33% | 99.33% | 100% | 100% | 99.67% | 100% | 5/5 |
| Pruned `IQ4_XS` | 47K / 546M | 316.6 MB | 711.2 tok/s | 1971 tok/s | 93.67% | **100.0%** | 100% | 100% | **100.0%** | 100% | 5/5 |
| **Pruned `IQ4_XS-q4emb` (Recommended)** | **47K / 546M** | **304.8 MB** | 725.1 tok/s | **2029 tok/s** | 93.33% | **100.0%** | **100%** | **100%** | **100.0%** | **100%** | **5/5** |
| **Pruned `IQ3_M` (Smallest Edge Tier)** | **47K / 546M** | **256.2 MB** | 663.1 tok/s | 1874 tok/s | **97.67%** | 99.0% | **100%** | **100%** | 99.67% | **100%** | **5/5** |

### From-Scratch Ultra-Tiny Sibling (`MiniNPC-119M-v4`, `v41_eval_300`)

| Tier | Size | Single-Stream | Batch-8 | Format | Discrete Bucket | Math-Free | Monologue | Trap Avoid | Multi-Step | Anti-Cliché |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 | 231.4 MB | 958.5 tok/s | 2703 tok/s | 89.0% | 99.67% | 100% | 100% | 100% | 99.67% | 100% |
| `Q8_0` | 123.9 MB | 932.9 tok/s | 2738 tok/s | 91.33% | **100%** | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`Q4_K_M`** | **92.8 MB** | 899.1 tok/s | 2819 tok/s | **92.0%** | 99.67% | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`IQ4_XS-q4emb`** | **66.0 MB** | **1010.0 tok/s** | **2881 tok/s** | 86.0% | 99.33% | **100%** | 99.67% | **100%** | 99.67% | **100%** |

> *Note on `119M`: As a from-scratch pretrained 119M research model, raw unconstrained exact copying of unseen long Chinese menu names is `<1%`; pair `MiniNPC-119M-v4` with `MenuTrieLogitsProcessor` (`scripts/eval/eval_v3_constrained.py`) for 100% menu faithfulness, or use `MiniNPC-0.8B-v4` (`256–305 MB`) for production zero-shot faithfulness out of the box.*

---

## 4. Repository Structure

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
│       └── judge_v4_35b.py          # LLM-as-a-Judge evaluator
├── requirements.txt
└── LICENSE
```

---

## 5. Quick Start

### Option A: Run `256 MB` GGUF Locally + Interactive Web Playground

Download any GGUF from [`111evan09/MiniNPC-0.8B-v4`](https://huggingface.co/111evan09/MiniNPC-0.8B-v4) (e.g., `gguf/mini_npc_v4_pruned-IQ3_M.gguf`):

```bash
# 1. Start llama-server
llama-server -m mini_npc_v4_pruned-IQ3_M.gguf --host 127.0.0.1 --port 9102 -ngl 99 -c 8192 -np 2

# 2. Launch Web Playground (pure Python stdlib in GGUF proxy mode, instant boot!)
python demo/serve_npc_v3.py --gguf_port 9102 --model_label "MiniNPC-0.8B-v4 IQ3_M (256MB)" --port 9000
```

Multi-model live switcher:
```bash
python demo/serve_npc_v3.py --models_json scripts/quant/models_9000.example.json --port 9000
```

### Option B: Reproduce Training & Lossless Vocab Pruning

```bash
# Stage 1: Domain Mid-training
python scripts/train/run_midtrain_v4.py \
  --init_model <base_model> --data data/midtrain.jsonl --out_dir runs/stage1_midtrain

# Stage 2: Tag-Weighted 4-Tag SFT
python scripts/train/run_sft_v3.py \
  --init_model runs/stage1_midtrain --train_data data/sft_train.jsonl \
  --run_dir runs/stage2_sft --max_len 2048 --epochs 2.0 --grad_ckpt

# Stage 3: Model Soup
python scripts/train/soup_v4.py \
  --ckpts runs/polish_a/final runs/polish_b/final --weights 0.55 0.45 --out runs/final_soup

# Stage 4: Lossless BPE Vocab Pruning
python scripts/quant/prune_vocab_v4.py --src runs/final_soup --dst runs/final_pruned
```

---

## License

- Code, Dataset (`MiniNPC-v4-Dataset`), and `MiniNPC-119M-v4`: **Apache-2.0**.
- `MiniNPC-0.8B-v4`: Fine-tuned from `Qwen/Qwen3.5-0.8B`, licensed under **Apache-2.0**.
