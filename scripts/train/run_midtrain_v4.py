#!/usr/bin/env python3
"""
Fast Packed-Sequence Domain Mid-training (Annealing) for Qwen3.5-0.8B-Base (pure text).
Uses cosine LR decay (5e-5 -> 5e-6) over packed 2048-token Chinese roleplay/game dialogue blocks.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min_lr", type=float, default=5e-6)
    ap.add_argument("--max_steps", type=int, default=500)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.init_model, trust_remote_code=True)
    eos = tok.eos_token_id

    t0 = time.time()
    all_ids = []
    for l in open(args.data, encoding="utf-8"):
        if not l.strip():
            continue
        txt = json.loads(l)["text"]
        ids = tok.encode(txt, add_special_tokens=False)
        all_ids.extend(ids)
        all_ids.append(eos)

    n_blocks = len(all_ids) // args.seq_len
    blocks = [all_ids[i * args.seq_len : (i + 1) * args.seq_len] for i in range(n_blocks)]
    print(f"[Midtrain] Packed {len(all_ids)/1e6:.2f}M tokens -> {n_blocks} blocks of {args.seq_len} in {time.time()-t0:.1f}s", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16, trust_remote_code=True).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    eff_bs = args.batch_size * args.grad_accum
    total_steps = min(args.max_steps, max(1, n_blocks // eff_bs))
    warmup = max(10, int(total_steps * 0.05))
    print(f"[Midtrain] eff_bs={eff_bs} ({eff_bs*args.seq_len:,} tok/step) | total_steps={total_steps} | total_tokens={total_steps*eff_bs*args.seq_len/1e6:.2f}M", flush=True)

    t_start = time.time()
    b_idx = 0
    for step in range(1, total_steps + 1):
        if step <= warmup:
            lr = args.lr * step / warmup
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            chunk = blocks[b_idx : b_idx + args.batch_size]
            b_idx = (b_idx + args.batch_size) % max(1, n_blocks - args.batch_size)
            x = torch.tensor(chunk, dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, labels=x)
                loss = out.loss / args.grad_accum
            loss.backward()
            loss_acc += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 50 == 0 or step == total_steps:
            el = (time.time() - t_start) / 60.0
            eta = el * (total_steps - step) / max(1, step)
            print(f"[Midtrain Step {step:4d}/{total_steps}] loss={loss_acc:.4f} lr={lr:.2e} elapsed={el:.1f}m ETA={eta:.1f}m", flush=True)

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"[Midtrain DONE] Saved -> {out_dir} in {(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
