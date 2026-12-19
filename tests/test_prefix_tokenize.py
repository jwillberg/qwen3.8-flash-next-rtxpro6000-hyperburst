"""Exactness + speed of prefix_tokenize on the real model tokenizer and chat template (CPU only).

Simulates agent conversations (tools, tool calls, tool results, unicode, a literal '<|im_end|>' in content, several
conversations interleaved) and checks every turn: prefix_encode(rendered) == tokenizer.encode(rendered).
"""
import json
import os
import random
import sys
import time

os.environ["SGLANG_PREFIX_TOKENIZE_MIN_CHARS"] = "0"
sys.path.insert(0, "/tmp/hb")
from transformers import AutoTokenizer  # noqa: E402

import prefix_tokenize as pt  # noqa: E402

tok = AutoTokenizer.from_pretrained("/model")
words = open("/opt/hyperburst/python/sglang/srt/server_args.py").read().split()
words += ["Hyvää päivää", "naïve café", "日本語テキスト", "emoji 🚀✅", "<|im_end|>", "<think>", "\n\n", "\t"]
tools = [{"type": "function", "function": {"name": "run", "description": "Run a shell command",
          "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}},
         {"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def say(r, n):
    return " ".join(r.choice(words) for _ in range(n))


def render(msgs, with_tools):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   tools=tools if with_tools else None)


r = random.Random(7)
convs = []
for c in range(6):
    msgs = [{"role": "system", "content": "You are agent %d. " % (c % 2) + say(r, 300)},
            {"role": "user", "content": say(r, 800)}]
    convs.append({"msgs": msgs, "tools": c % 3 != 2})

checked = mism = 0
t_full = t_pref = 0.0
for step in range(60):
    conv = r.choice(convs)
    m = conv["msgs"]
    kind = r.random()
    if kind < 0.45 and conv["tools"]:
        call_id = "call_%d" % step
        m.append({"role": "assistant", "content": say(r, 40),
                  "tool_calls": [{"id": call_id, "type": "function",
                                  "function": {"name": "run", "arguments": {"cmd": say(r, 6)}}}]})
        m.append({"role": "tool", "tool_call_id": call_id, "content": say(r, r.choice([200, 2000, 8000]))})
    elif kind < 0.8:
        m.append({"role": "assistant", "content": say(r, 120)})
        m.append({"role": "user", "content": say(r, r.choice([30, 600, 3000]))})
    else:
        m.append({"role": "assistant", "reasoning_content": say(r, 80), "content": say(r, 60)})
        m.append({"role": "user", "content": say(r, 200)})
    text = render(m, conv["tools"])
    a = time.perf_counter(); full = tok.encode(text); b = time.perf_counter()
    got = pt.prefix_encode(tok, text); c = time.perf_counter()
    t_full += b - a; t_pref += c - b
    checked += 1
    if got != full:
        mism += 1
        print("MISMATCH step", step, len(got), len(full))

st = pt._instances[id(tok)].stats
print(json.dumps({"turns": checked, "mismatches": mism, "full_encode_ms": round(t_full * 1e3),
                  "prefix_encode_ms": round(t_pref * 1e3), "stats": st,
                  "last_prompt_tokens": len(full)}))

# One long agent history: time per turn at ~150k tokens
r2 = random.Random(9)
msgs = [{"role": "system", "content": say(r2, 2000)}]
for i in range(40):
    msgs += [{"role": "user", "content": say(r2, 1500)}, {"role": "assistant", "content": say(r2, 150)}]
for turn in range(4):
    msgs.append({"role": "user", "content": "turn %d " % turn + say(r2, 300)})
    text = render(msgs, True)
    a = time.perf_counter(); full = tok.encode(text); b = time.perf_counter()
    got = pt.prefix_encode(tok, text); c = time.perf_counter()
    print("long turn %d: %d tokens, full %.0f ms, prefix %.0f ms, equal=%s" % (
        turn, len(full), (b - a) * 1e3, (c - b) * 1e3, got == full))
    msgs.append({"role": "assistant", "content": say(r2, 100)})
