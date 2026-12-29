#!/usr/bin/env python3
"""
Model Soup Utility for Qwen3.5-0.8B (AutoModelForCausalLM, pure-text):
Weighted parameter averaging across 2-4 same-basin checkpoints with exact tokenizer/config copy.
"""

import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    assert len(args.ckpts) == len(args.weights), "ckpts and weights length mismatch"
    wsum = sum(args.weights)
    weights = [w / wsum for w in args.weights]
    print(f"[Soup v4] Merging {len(args.ckpts)} ckpts with normalized weights {[round(w, 4) for w in weights]}", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(args.ckpts[0], torch_dtype=torch.bfloat16, trust_remote_code=True)
    sd = {k: v.float() * weights[0] for k, v in base_model.state_dict().items()}

    for ckpt, w in zip(args.ckpts[1:], weights[1:]):
        m = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True)
        msd = m.state_dict()
        for k in sd:
            sd[k].add_(msd[k].float(), alpha=w)
        del m, msd

    out_sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
    base_model.load_state_dict(out_sd, strict=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(out_dir, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(args.ckpts[0], trust_remote_code=True)
    tok.save_pretrained(out_dir)
    print(f"[Soup v4] Saved merged checkpoint -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
