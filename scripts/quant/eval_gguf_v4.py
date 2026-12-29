#!/usr/bin/env python3
"""
Fast GGUF Quantization Quality & Speed Evaluator for MiniNPC v4 (Qwen3.5-0.8B):
Starts llama-server on a dedicated local port (default 9101), evaluates any GGUF checkpoint on:
  - v41_eval_300.jsonl (300 held-out daily scheduling & work-result replanning rows)
  - 5 exact Live Probes (Turn #27, Turn #28, Shen Mo, Interruption, Adversarial)
Measures exact file size (MB), throughput (tok/s), and all 8 structured quality metrics
so we can directly compare BF16 vs Q8_0 vs Q5_K_M vs Q4_K_M vs IQ4_XS!
"""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/workspace/pretrain_vla/v4")
from eval_v4_scenarios import LIVE_PROBES, SEP_STR, extract_tag, parse_action_names, score_row


def wait_server(port: int, timeout: float = 60.0):
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def complete_one(port: int, prompt: str, max_tokens: int = 384) -> tuple[str, int, float]:
    url = f"http://127.0.0.1:{port}/completion"
    payload = json.dumps({
        "prompt": prompt + SEP_STR,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    txt = data.get("content", "").strip()
    n_tok = int(data.get("tokens_predicted", 0))
    return txt, n_tok, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--server_bin", default="/workspace/tools/llama.cpp/build/bin/llama-server")
    ap.add_argument("--eval_data", default="/workspace/pretrain_vla/v4/v41_eval_300.jsonl")
    ap.add_argument("--port", type=int, default=9101)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gguf_path = Path(args.gguf)
    size_mb = round(gguf_path.stat().st_size / (1024 * 1024), 1)
    print(f"[GGUF Eval] Starting llama-server for {gguf_path.name} ({size_mb} MB) on port {args.port}...", flush=True)

    cmd = [
        args.server_bin,
        "-m", str(gguf_path),
        "--port", str(args.port),
        "--host", "127.0.0.1",
        "-ngl", "99",
        "-c", str(4096 * args.parallel),
        "-np", str(args.parallel),
        "--log-disable",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_server(args.port, timeout=60.0):
            raise RuntimeError(f"llama-server failed to start on port {args.port}")

        rows = [json.loads(l) for l in open(args.eval_data, encoding="utf-8") if l.strip()]
        prompts = [r["prompt"] if "prompt" in r else r["text"].split(SEP_STR, 1)[0] for r in rows]

        t0 = time.time()
        resps = [None] * len(prompts)
        total_toks = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs = {ex.submit(complete_one, args.port, p): i for i, p in enumerate(prompts)}
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                txt, nt, _ = fut.result()
                resps[i] = txt
                total_toks += nt
        el = time.time() - t0
        agg_tok_s = round(total_toks / max(el, 1e-3), 1)

        # Measure single-stream latency/tok_s on the 5 Live Probes
        probe_results = []
        single_toks, single_dt = 0, 0.0
        for p in LIVE_PROBES:
            txt, nt, dt = complete_one(args.port, p["prompt"])
            single_toks += nt
            single_dt += dt
            sc = score_row(p["prompt"], txt, p["valid_actions"], "daily" if "morning" in p["id"] else "replan")
            names = parse_action_names(extract_tag(txt, "action"))
            sc["custom_trap_avoided"] = not any(n in set(p["trap_actions"]) for n in names)
            probe_results.append({"id": p["id"], "title": p["title"], "score": sc, "response": txt})
        single_tok_s = round(single_toks / max(single_dt, 1e-3), 1)

        all_scores = []
        by_mode = {}
        for r, p, resp in zip(rows, prompts, resps):
            mode = r.get("mode", "unknown")
            sc = score_row(p, resp, r.get("valid_actions", []), mode)
            all_scores.append(sc)
            by_mode.setdefault(mode, []).append(sc)

        def agg(arr):
            n = max(1, len(arr))
            keys = ["fmt_ok", "faithful", "say_clean", "bucket_ok", "math_free", "monologue_ok", "trap_avoided", "multi_step_ok", "cliche_free"]
            d = {k: round(100.0 * sum(1 for x in arr if x[k]) / n, 2) for k in keys}
            d["avg_steps"] = round(sum(x["n_steps"] for x in arr) / n, 2)
            d["n"] = len(arr)
            return d

        summary = {
            "gguf": str(gguf_path),
            "name": gguf_path.name,
            "size_mb": size_mb,
            "elapsed_sec": round(el, 1),
            "batch_tok_s": agg_tok_s,
            "single_stream_tok_s": single_tok_s,
            "overall": agg(all_scores),
            "by_mode": {k: agg(v) for k, v in by_mode.items()},
            "live_probes": probe_results,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        ov = summary["overall"]
        print("=" * 80)
        print(f"[GGUF Eval DONE] {gguf_path.name} | size={size_mb} MB | single={single_tok_s} tok/s | batch8={agg_tok_s} tok/s")
        print(
            f"  OVERALL (n={ov['n']}): fmt={ov['fmt_ok']}% | faithful={ov['faithful']}% | "
            f"bucket={ov['bucket_ok']}% | math_free={ov['math_free']}% | mono={ov['monologue_ok']}% | "
            f"trap={ov['trap_avoided']}% | multi_step={ov['multi_step_ok']}% (avg={ov['avg_steps']}) | cliche_free={ov['cliche_free']}%"
        )
        for pr in probe_results:
            s = pr["score"]
            print(f"  [{pr['id']}] steps={s['n_steps']} faith={s['faithful']} bucket={s['bucket_ok']} math_free={s['math_free']} mono={s['monologue_ok']} trap={s['custom_trap_avoided']}")
        print("=" * 80)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
