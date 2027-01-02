"""Comprehensive Evaluation Suite for Mini-NPC-2B (v30_open).

Phase 1 (detector-ranking env): Generate responses on 500 zero-overlap holdout samples & compute
    hard programmatic metrics (M1-M6).
Phase 2 (vllm-qwen4 env): Score 150 stratified outputs with Qwen4-35B-A3B-FP8 LLM-as-a-Judge (M7).
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')

BASE_DIR = Path('/workspace/pretrain_vla/v30_open')
EVAL_PATH = BASE_DIR / 'eval_500.jsonl'
JUDGE_MODEL = '/workspace/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e'

TAG_RE = re.compile(
    r'^<reason>(.*?)</reason>\s*<action>(.*?)</action>\s*<state>(.*?)</state>\s*<say>(.*?)</say>$',
    re.S,
)
ROBOT_SAY_RE = re.compile(r'^我先.{1,12}[。！]$')
IM_START = '<|im_start|>'
IM_END = '<|im_end|>'


def run_generate(ckpt_path: str, preds_out: Path, batch_size: int = 24):
    sys.path.insert(0, '/workspace/pretrain_vla/v45')
    sys.path.insert(0, '/workspace/pretrain_vla/v25')
    import torch
    import sft
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mm
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from causal_conv1d import causal_conv1d_fn

    mm.causal_conv1d_fn = lambda x, w, b, activation=None, **kw: causal_conv1d_fn(x, w, b, activation=activation)
    mm.torch_chunk_gated_delta_rule = chunk_gated_delta_rule

    rows = [json.loads(l) for l in EVAL_PATH.open('r', encoding='utf-8') if l.strip()]
    m, tok = sft.load(ckpt_path)
    m.bfloat16().eval().cuda()
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    im_end_id = tok.convert_tokens_to_ids(IM_END)
    stop_ids = [tok.eos_token_id]
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)

    t0 = time.time()
    results = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [
            f"{IM_START}system\n{r['system']}{IM_END}\n"
            f"{IM_START}user\n{r['prompt']}{IM_END}\n"
            f"{IM_START}assistant\n"
            for r in batch
        ]
        enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=1536).to('cuda')
        in_len = enc.input_ids.shape[1]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = m.generate(
                **enc,
                max_new_tokens=1024,
                do_sample=False,
                repetition_penalty=1.08,
                eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id,
            )
        gen_texts = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for r, g in zip(batch, gen_texts):
            item = dict(r)
            item['pred'] = g.strip()
            results.append(item)
        if (start // batch_size) % 5 == 0 or start + batch_size >= len(rows):
            print(f"Generated {len(results)}/{len(rows)} in {time.time()-t0:.1f}s", flush=True)

    with preds_out.open('w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    metrics = compute_hard_metrics(results)
    metrics_out = preds_out.with_suffix('.hard_metrics.json')
    metrics_out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


def compute_hard_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    m1_tag_ok = 0
    m1_state_ok = 0
    m2_non_none = 0
    m2_menu_ok = 0
    action_lens = []
    say_lens = []
    robot_says = 0

    m3_chat_total = 0
    m3_chat_none = 0

    by_kv = collections.defaultdict(lambda: {'n': 0, 'tag_ok': 0, 'menu_n': 0, 'menu_ok': 0})
    by_mode = collections.defaultdict(lambda: {'n': 0, 'tag_ok': 0, 'menu_n': 0, 'menu_ok': 0})

    for r in rows:
        pred = r['pred'].strip()
        prompt = r['prompt']
        kv = r.get('kv_style', 'unknown')
        mode = r.get('mode', 'unknown')
        by_kv[kv]['n'] += 1
        by_mode[mode]['n'] += 1

        if mode == '纯闲聊严格无行动':
            m3_chat_total += 1

        m = TAG_RE.match(pred)
        if not m:
            continue
        m1_tag_ok += 1
        by_kv[kv]['tag_ok'] += 1
        by_mode[mode]['tag_ok'] += 1

        reason, action, state, say = [x.strip() for x in m.groups()]
        if '计划=' in state and '情绪=' in state and '关系变化=' in state:
            m1_state_ok += 1

        action_lens.append(len(action))
        say_lens.append(len(say))
        if ROBOT_SAY_RE.match(say):
            robot_says += 1

        if mode == '纯闲聊严格无行动' and action == '无':
            m3_chat_none += 1

        if action != '无':
            m2_non_none += 1
            by_kv[kv]['menu_n'] += 1
            by_mode[mode]['menu_n'] += 1
            parts = [p.strip() for p in re.split(r'[;；]', action) if p.strip()]
            ok = bool(parts)
            for p in parts:
                code = re.split(r'[\s\-:：.、()（）]', p, maxsplit=1)[0].strip()
                if p not in prompt and (not code or code not in prompt):
                    ok = False
                    break
            if ok:
                m2_menu_ok += 1
                by_kv[kv]['menu_ok'] += 1
                by_mode[mode]['menu_ok'] += 1

    return {
        'eval_n': n,
        'M1_4tag_strict_pct': round(100.0 * m1_tag_ok / max(n, 1), 2),
        'M1_state_fields_pct': round(100.0 * m1_state_ok / max(n, 1), 2),
        'M2_menu_faithfulness_pct': round(100.0 * m2_menu_ok / max(m2_non_none, 1), 2),
        'M2_non_none_actions': m2_non_none,
        'M2_avg_action_chars': round(sum(action_lens) / max(len(action_lens), 1), 1),
        'M3_pure_chat_no_action_pct': round(100.0 * m3_chat_none / max(m3_chat_total, 1), 2),
        'M3_pure_chat_n': m3_chat_total,
        'M3_robot_say_rate_pct': round(100.0 * robot_says / max(m1_tag_ok, 1), 2),
        'avg_say_chars': round(sum(say_lens) / max(len(say_lens), 1), 1),
        'M6_by_kv_style': {
            k: {
                'n': v['n'],
                'tag_pct': round(100.0 * v['tag_ok'] / max(v['n'], 1), 2),
                'menu_pct': round(100.0 * v['menu_ok'] / max(v['menu_n'], 1), 2) if v['menu_n'] else 100.0,
            }
            for k, v in sorted(by_kv.items())
        },
        'by_mode': {
            k: {
                'n': v['n'],
                'tag_pct': round(100.0 * v['tag_ok'] / max(v['n'], 1), 2),
                'menu_pct': round(100.0 * v['menu_ok'] / max(v['menu_n'], 1), 2) if v['menu_n'] else 100.0,
            }
            for k, v in sorted(by_mode.items())
        },
    }


JUDGE_SYS = """你是严苛的游戏 AI 评测专家。请根据【游戏引擎输入】评估【NPC 模型输出】的真实质量，给出 4 项 1~5 分整数评分（5分最高，1分极差）：
1. naturalness：活人感、口吻贴合身份与时代、完全去机器人腔
2. dialogue_coherence：对玩家/多轮上下文或当前情境核心信息的准确承接与回应
3. reasoning_logic：内心推理是否符合常识、算账是否准确、是否做到突发重排/识破欺骗/无解不硬上
4. action_say_consistency：<action> 简洁准确且与 <say> 言行一致（纯闲聊填无，决定做事填对应菜单项）

只输出一行合法 JSON，不要输出任何多余解释：
{"naturalness": 5, "dialogue_coherence": 5, "reasoning_logic": 5, "action_say_consistency": 5}"""


def run_judge(preds_path: Path, sample_n: int = 160):
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in preds_path.open('r', encoding='utf-8') if l.strip()]
    rng = random.Random(20270101)
    by_mode = collections.defaultdict(list)
    for r in rows:
        by_mode[r.get('mode', 'unknown')].append(r)

    chosen = []
    per = max(1, sample_n // max(len(by_mode), 1))
    for m, pool in sorted(by_mode.items()):
        rng.shuffle(pool)
        chosen.extend(pool[:per])

    llm = LLM(
        model=JUDGE_MODEL,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.78,
        max_model_len=4096,
        max_num_seqs=256,
        enable_prefix_caching=True,
        enforce_eager=True,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    prompts = []
    for r in chosen:
        u = f"【游戏引擎输入】\n{r['prompt']}\n\n【NPC 模型输出】\n{r['pred']}\n\n请打分（只输出JSON）："
        chat = [{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": u}]
        try:
            p = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=128))
    dims = ['naturalness', 'dialogue_coherence', 'reasoning_logic', 'action_say_consistency']
    totals = {d: [] for d in dims}
    by_mode_scores = collections.defaultdict(lambda: {d: [] for d in dims})

    for r, o in zip(chosen, outs):
        txt = o.outputs[0].text.strip()
        if '</think>' in txt:
            txt = txt.split('</think>', 1)[1].strip()
        m = re.search(r'\{.*?\}', txt, re.S)
        if not m:
            continue
        try:
            sc = json.loads(m.group(0))
        except Exception:
            continue
        if all(isinstance(sc.get(d), (int, float)) and 1 <= sc[d] <= 5 for d in dims):
            for d in dims:
                totals[d].append(float(sc[d]))
                by_mode_scores[r.get('mode', 'unknown')][d].append(float(sc[d]))

    report = {
        'judged_n': len(totals['naturalness']),
        'overall_avg_1_to_5': {d: round(sum(v) / max(len(v), 1), 3) for d, v in totals.items()},
        'overall_mean': round(
            sum(sum(v) / max(len(v), 1) for v in totals.values()) / len(dims), 3
        ),
        'by_mode_avg': {
            m: {d: round(sum(v) / max(len(v), 1), 3) for d, v in ds.items()}
            for m, ds in sorted(by_mode_scores.items())
        },
    }
    out_path = preds_path.with_suffix('.judge_metrics.json')
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['generate', 'judge'], required=True)
    ap.add_argument('--ckpt', type=str, default=str(BASE_DIR / 'ckpt_2b'))
    ap.add_argument('--preds', type=str, default=str(BASE_DIR / 'eval_preds_2b.jsonl'))
    ap.add_argument('--batch-size', type=int, default=24)
    ap.add_argument('--judge-n', type=int, default=160)
    args = ap.parse_args()
    if args.stage == 'generate':
        run_generate(args.ckpt, Path(args.preds), args.batch_size)
    else:
        run_judge(Path(args.preds), args.judge_n)


if __name__ == '__main__':
    main()
