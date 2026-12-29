#!/usr/bin/env python3
"""
MiniNPC-119M v3 Balanced 4-Tag Long-Context Curriculum SFT.
  - Strict input loss masking (labels = -100 on prompt -> input typos NEVER learned!)
  - Balanced tag loss weights: <reason> 1.3x, <action> 1.8x, <state> 1.0x, <say> 1.3x
  - Supports Stage 3a (max_len=2048) and Stage 3b (max_len=6144) with grad checkpointing.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SEP_STR = "\n<response>\n"


def build_weighted_example(prompt: str, response: str, tok, max_len: int, tag_w: dict):
    p_ids = tok.encode(prompt + SEP_STR, add_special_tokens=False)
    r_ids = tok.encode(response, add_special_tokens=False) + [tok.eos_token_id]

    if len(p_ids) + len(r_ids) > max_len:
        # Never truncate response; trim middle of prompt if needed
        keep_p = max(128, max_len - len(r_ids))
        head = keep_p // 2
        tail = keep_p - head
        p_ids = p_ids[:head] + p_ids[-tail:]

    ids = p_ids + r_ids
    labels = [-100] * len(p_ids) + r_ids
    weights = [0.0] * len(p_ids)

    # Assign balanced per-token weights by scanning decoded response tag spans
    cur_tag = "other"
    buf = ""
    for tid in r_ids:
        piece = tok.decode([tid], skip_special_tokens=False)
        buf += piece
        for t in ("reason", "action", "state", "say"):
            if f"<{t}>" in buf[-12:]:
                cur_tag = t
            elif f"</{t}>" in buf[-12:]:
                cur_tag = "other"
        weights.append(tag_w[cur_tag])

    return ids, labels, weights


def collate_batch(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    # Pad to multiple of 8 for TensorCore efficiency
    max_l = ((max_l + 7) // 8) * 8
    bs = len(batch)
    inp = torch.full((bs, max_l), pad_id, dtype=torch.long)
    lab = torch.full((bs, max_l), -100, dtype=torch.long)
    wt = torch.zeros((bs, max_l), dtype=torch.float32)
    attn = torch.zeros((bs, max_l), dtype=torch.long)
    for i, (ids, labels, weights) in enumerate(batch):
        L = len(ids)
        inp[i, :L] = torch.tensor(ids, dtype=torch.long)
        lab[i, :L] = torch.tensor(labels, dtype=torch.long)
        wt[i, :L] = torch.tensor(weights, dtype=torch.float32)
        attn[i, :L] = 1
    return inp, lab, wt, attn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_model", required=True)
    ap.add_argument("--train_data", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--max_len", type=int, default=6144)
    ap.add_argument("--min_prompt_chars", type=int, default=0)
    ap.add_argument("--max_prompt_chars", type=int, default=100000)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--w_reason", type=float, default=1.3)
    ap.add_argument("--w_action", type=float, default=1.8)
    ap.add_argument("--w_state", type=float, default=1.0)
    ap.add_argument("--w_say", type=float, default=1.3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.init_model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    raw_rows = [json.loads(line) for line in open(args.train_data, encoding="utf-8")]
    rows = [r for r in raw_rows if args.min_prompt_chars <= len(r["prompt"]) <= args.max_prompt_chars]
    print(f"[SFT v3] Loaded {len(rows)}/{len(raw_rows)} examples | max_len={args.max_len}", flush=True)

    # Pre-tokenize on CPU (fast!)
    tag_w = {"reason": args.w_reason, "action": args.w_action, "state": args.w_state, "say": args.w_say, "other": 1.0}
    t_tok = time.time()
    dataset = [build_weighted_example(r["prompt"], r["response"], tok, args.max_len, tag_w) for r in rows]
    avg_len = sum(len(x[0]) for x in dataset) / max(1, len(dataset))
    print(f"[SFT v3] Tokenized {len(dataset)} examples in {time.time()-t_tok:.1f}s (avg_tok={avg_len:.0f}) | tag_w={tag_w}", flush=True)

    try:
        model = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False).cuda()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16, trust_remote_code=True).cuda()
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": nodecay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, len(dataset) // eff_bs)
    total_steps = int(round(steps_per_epoch * args.epochs))
    warmup_steps = max(10, int(total_steps * args.warmup_ratio))
    print(f"[SFT v3] eff_bs={eff_bs} | total_steps={total_steps} | warmup={warmup_steps}", flush=True)

    t0 = time.time()
    step = 0
    order = list(range(len(dataset)))
    ptr = 0
    random.shuffle(order)

    model.train()
    while step < total_steps:
        step += 1
        if step <= warmup_steps:
            lr = args.lr * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if ptr + args.batch_size > len(order):
                random.shuffle(order)
                ptr = 0
            idxs = order[ptr : ptr + args.batch_size]
            ptr += args.batch_size
            inp, lab, wt, attn = collate_batch([dataset[i] for i in idxs], pad_id)
            inp, lab, wt, attn = inp.cuda(non_blocking=True), lab.cuda(non_blocking=True), wt.cuda(non_blocking=True), attn.cuda(non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = lab[:, 1:].contiguous()
                shift_wt = wt[:, 1:].contiguous()

                per_tok = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view_as(shift_labels)
                mask = (shift_labels != -100).float() * shift_wt
                loss = (per_tok * mask).sum() / mask.sum().clamp_min(1.0)
                (loss / args.grad_accum).backward()
                step_loss += loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0 or step == 1 or step == total_steps:
            elapsed = (time.time() - t0) / 60.0
            eta = elapsed * (total_steps - step) / max(1, step)
            print(f"[SFT Step {step:4d}/{total_steps}] loss={step_loss:.4f} lr={lr:.2e} elapsed={elapsed:.1f}m ETA={eta:.1f}m", flush=True)

        if steps_per_epoch > 0 and step % steps_per_epoch == 0 and step < total_steps:
            ep_idx = step // steps_per_epoch
            ep_dir = run_dir / f"ckpt_ep{ep_idx}"
            model.save_pretrained(ep_dir)
            tok.save_pretrained(ep_dir)
            print(f"[SFT v3 Saved] {ep_dir}", flush=True)

    out_ckpt = run_dir / "ckpt"
    model.save_pretrained(out_ckpt)
    tok.save_pretrained(out_ckpt)
    print(f"[SFT v3 DONE] Saved -> {out_ckpt} in {(time.time()-t0)/60.0:.1f}m", flush=True)


if __name__ == "__main__":
    main()
