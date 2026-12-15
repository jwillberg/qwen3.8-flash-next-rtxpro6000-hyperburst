#!/usr/bin/env python3
"""Replay recorded chat requests against an OpenAI-compatible server and check the replies.

Each input file is JSON with `messages` and optional `tools` (OpenAI chat format), exactly as an
application sent them. The reply is streamed, so the script measures the time to the first token
(prefill of a long context) as well as decode speed, and it checks what an agent needs:

- the call finished with `stop` or `tool_calls`, not `length`;
- there is an answer or at least one tool call (an empty reply is a failure);
- every tool call names a tool that was offered, its arguments parse as a JSON object and carry
  the tool's required parameters.

Usage:
    replay.py --url http://127.0.0.1:8001 --model qwen3.8-flash-next [--key-env HB_API_KEY]
              [--parallel 1] [--repeat 1] [--max-tokens 60000] --out results.jsonl FILE...
Standard library only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def check_tool_calls(tool_calls: list[dict], tools: list[dict] | None) -> list[str]:
    """Problems with the tool calls of one reply; empty when every call is well formed."""
    offered = {tool["function"]["name"]: tool["function"] for tool in tools or []}
    problems = []
    for call in tool_calls:
        name = call.get("name", "")
        if name not in offered:
            problems.append(f"unknown tool {name!r}")
            continue
        try:
            arguments = json.loads(call.get("arguments") or "")
        except json.JSONDecodeError as error:
            problems.append(f"{name}: arguments are not JSON ({error.msg})")
            continue
        if not isinstance(arguments, dict):
            problems.append(f"{name}: arguments are not an object")
            continue
        required = offered[name].get("parameters", {}).get("required", [])
        missing = [key for key in required if key not in arguments]
        if missing:
            problems.append(f"{name}: missing {missing}")
    return problems


def replay_once(path: Path, args: argparse.Namespace, round_number: int) -> dict:
    """Send one recorded request, stream the reply and return what was measured."""
    recorded = json.loads(path.read_text())
    body = {
        "model": args.model,
        "messages": recorded["messages"],
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if recorded.get("tools"):
        body["tools"] = recorded["tools"]
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(args.key_env, "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers
    )
    started = time.monotonic()
    first_token = None
    answer, reasoning, finish, usage = [], [], None, {}
    calls: dict[int, dict] = {}
    error = ""
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            for raw_line in response:
                line = raw_line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if (piece or delta.get("tool_calls")) and first_token is None:
                        first_token = time.monotonic() - started
                    answer.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or "")
                    for part in delta.get("tool_calls") or []:
                        slot = calls.setdefault(part.get("index", 0), {"name": "", "arguments": ""})
                        function = part.get("function") or {}
                        slot["name"] += function.get("name") or ""
                        slot["arguments"] += function.get("arguments") or ""
                    finish = choice.get("finish_reason") or finish
    except Exception as exception:  # noqa: BLE001 - a failed call is a result, not a crash
        error = f"{type(exception).__name__}: {exception}"
    seconds = time.monotonic() - started
    tool_calls = [calls[index] for index in sorted(calls)]
    completion = usage.get("completion_tokens") or 0
    decode_seconds = seconds - (first_token or 0)
    text = "".join(answer)
    problems = check_tool_calls(tool_calls, recorded.get("tools"))
    if error:
        verdict = "error"
    elif finish == "length":
        verdict = "length"
    elif not text.strip() and not tool_calls:
        verdict = "empty"
    elif problems:
        verdict = "bad_tool_call"
    else:
        verdict = "ok"
    return {
        "file": path.stem,
        "round": round_number,
        "verdict": verdict,
        "finish": finish,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion,
        "seconds": round(seconds, 1),
        "first_token_seconds": round(first_token, 1) if first_token else None,
        "decode_tokens_per_second": round(completion / decode_seconds, 1) if decode_seconds > 0 else None,
        "tool_calls": [call["name"] for call in tool_calls],
        "tool_call_problems": problems,
        "answer_chars": len(text),
        "reasoning_chars": len("".join(reasoning)),
        "error": error,
    }


def main() -> int:
    """Replay the files, print one line per call and a summary, write results as JSON lines."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--key-env", default="HB_API_KEY", help="environment variable holding the API key")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=60000)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = [(path, round_number) for round_number in range(1, args.repeat + 1) for path in args.files]
    started = time.monotonic()
    results = []
    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool, args.out.open("a") as out:
        futures = [pool.submit(replay_once, path, args, round_number) for path, round_number in jobs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            out.write(json.dumps(result) + "\n")
            out.flush()
            print(
                f"{result['file']:<12} r{result['round']} {result['verdict']:<13} finish={result['finish']} "
                f"in={result['prompt_tokens']} out={result['completion_tokens']} "
                f"ttft={result['first_token_seconds']}s {result['decode_tokens_per_second']} tok/s "
                f"tools={result['tool_calls']} {'; '.join(result['tool_call_problems'])} {result['error']}",
                flush=True,
            )
    wall = time.monotonic() - started
    tokens = sum(result["completion_tokens"] for result in results)
    verdicts: dict[str, int] = {}
    for result in results:
        verdicts[result["verdict"]] = verdicts.get(result["verdict"], 0) + 1
    print(f"all {len(results)} calls in {wall:.0f}s, {tokens} tokens, {tokens / wall:.0f} tok/s together, {verdicts}")
    return 0 if verdicts.get("ok", 0) == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
