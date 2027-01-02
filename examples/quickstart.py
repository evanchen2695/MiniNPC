"""Minimal quickstart for MiniNPC-1.1-2B / MiniNPC-1.1-0.8B with direct ChatML & 4-tag parser."""
import argparse
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "你是一个运行在游戏引擎中的智能 NPC 大脑。请阅读游戏引擎传入的当前状态、情报、对话记录与可选行动，"
    "严格输出 <reason>、<action>、<state>、<say> 四个标签：\n"
    "<reason>简洁犀利的内心思考、利弊算账或情绪判断</reason>\n"
    "<action>极简可执行指令（严格来自可选行动编号/名称，多项用 ; 隔开；纯对话/拒绝/无解填 无）</action>\n"
    "<state>计划=... | 情绪=... | 关系变化=无/小幅+1/中幅+2/大幅+3/小幅-1/中幅-2/大幅-3</state>\n"
    "<say>贴合角色身份、时代口吻与多轮对话上下文的自然活人台词</say>"
)

SAMPLE_PROMPT = """[角色] 老赵（城门守卫）
[时间] 亥时三刻
[状态] 值夜班，困倦，佩刀在手，刚收到城防令严查夜间出入
[玩家说] 哥们，行个方便放我出城，这十两银子拿去买酒。
[可选行动]
A1-严词拒绝并驱离
A2-暗中收银放行
A3-盘问其出城缘由与路引"""

TAG_RE = re.compile(
    r"<reason>(.*?)</reason>\s*<action>(.*?)</action>\s*<state>(.*?)</state>\s*<say>(.*?)</say>",
    re.S,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="111evan09/MiniNPC-1.1-2B")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{SAMPLE_PROMPT}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.45,
            top_p=0.9,
            repetition_penalty=1.08,
            do_sample=True,
        )
    text = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print("=== RAW OUTPUT ===\n" + text)
    m = TAG_RE.search(text)
    if m:
        print("\n=== PARSED 4-TAG ===")
        for k, v in zip(("reason", "action", "state", "say"), m.groups()):
            print(f"[{k}] {v.strip()}")


if __name__ == "__main__":
    main()
