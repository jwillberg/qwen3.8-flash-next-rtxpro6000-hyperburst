# Results

All on one RTX PRO 6000 Blackwell (96 GB, driver 595.104.02) per server, checkpoint
[jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4)
with its own MTP layers, temperature 1.0, `max_tokens` 60,000, December 2026. "pennyroyal" is
the [jpezzulli image](https://github.com/jpezzulli/sglang-rtxpro6000) this image is built on, as
it runs by default (`k=10` active experts, native MTP).

## The benchmark

Five coding tasks from a real run of our agent system, each asking for one function or class of
a Python project, with the thinking level `xhigh` unless noted. Each answer goes into a copy of
the project, and the project's linter and 464 tests run on it; a task passes when all tests pass
(see [bench/README.md](../bench/README.md)).

One task (`OcrTools.ocr`) passed in no run on any engine or level. Its prompt says to check that
the `ocr` alias "is not empty" but does not show that an alias is a list of model names; every
model checked for a string, and that one wrong guess fails six tests. The task is a fair test of
nothing but guessing, so the best possible score is 4 of 5. It is counted like the others.

Speeds are decode tokens per second of one request, or the total of all requests together when
several run at once. Speculative-decoding acceptance is computed from the server's counters
(`generation_tokens_total / spec_verify_calls_total`), not from its short-window gauge.

## One request at a time

| Engine | Wall time, 5 tasks | Tokens | tok/s per request | Tasks passed | Failed calls |
|---|---|---|---|---|---|
| pennyroyal | 842 s | 133,829 | 154–178 | 2 of 5 | 0 of 5 |
| Hyperburst `normal`, `xhigh` | **529 s** | 160,445 | **298–326** | 3 of 5 | 1 of 5 ran to `max_tokens` |
| Hyperburst `normal`, `medium`, 3 runs | 44–55 s | 17k–23k | 363–481 | 2 of 5 each | 0 of 15 |

Acceptance: pennyroyal about 2.55 tokens per verify step, Hyperburst `xhigh` 2.65.

Over every run of the benchmark at `xhigh` on Hyperburst (one at a time and several at once,
45 task answers) 21 passed (47 %); at `medium` 6 of 15 (40 %). The task that `xhigh` gets right
and `medium` does not is `parse_pages`, an edge-case-heavy parser: about half of the `xhigh`
answers passed it, no `medium` answer did.

## Several requests at once

Ten tasks (the five, twice) at `xhigh`, no thinking budget, `WA_MEM_FRACTION` 0.92:

| Requests at once | `CONC` | Together | Per request | Wall time | Ran to `max_tokens` |
|---|---|---|---|---|---|
| 4 | 4 | 616 tok/s | — | 505 s | 1 |
| 6 | 8 | 697 tok/s | 131–151 tok/s | 396 s | 0 |
| 8 | 8 | 721 tok/s | 120–141 tok/s | 462 s | 1 |

The same ten tasks with the thinking budget, eight at once, `WA_MEM_FRACTION` 0.93:

| Thinking budget | Together | Wall time | Tasks passed | Ran to `max_tokens` | Broken answer |
|---|---|---|---|---|---|
| none | 721 tok/s | 462 s | 5 of 10 | 1 | 0 |
| 32,768 | 738 tok/s | 320 s | 5 of 10 | 0 | 1 |
| 16,384 | 644 tok/s | 278 s | 5 of 10 | 0 | 1 |
| 65,536 | 693 tok/s | 468 s | 5 of 10 | 0 | 0 |
| 131,072 (default) | 715 tok/s | 431 s | 5 of 10 | 0 | 0 |

What a broken answer is, and why 131,072 is the default: [settings.md](settings.md#thinking-budget).

## Long agent prompts with tool calls

Eight requests recorded from our agent system and sent again as they were: four plain coding
requests of 14k–30k tokens, and four agent turns of 22k–201k tokens with their tools, where the
answer must be a valid tool call (offered tool name, a JSON object, its required arguments).
Judged by [bench/replay.py](../bench/replay.py).

| Setup | At once | Result | Together |
|---|---|---|---|
| 0.92, `CONC=4`, `xhigh`, no budget | 4 | 7 ok, 1 ran to `max_tokens` | — |
| 0.92, `CONC=8`, `xhigh`, no budget | 8 | 7 ok, 1 ran to `max_tokens` | 498 tok/s |
| 0.94, `CONC=8`, `xhigh`, no budget | 8 | 8 ok; time to first token 7–27 s | — |
| 0.94, `CONC=8`, budget 32,768 | 8 | **all 8 failed**: out-of-memory crash at start | — |
| 0.93, `CONC=8`, budget 32,768 | 8 | 8 ok | 421 tok/s |
| 0.93, `CONC=8`, budget 16,384 | 8 | 8 ok | 499 tok/s |
| 0.93, `CONC=8`, budget 65,536 | 8 | 8 ok | 499 tok/s |
| 0.93, `CONC=8`, budget 131,072 | 8 | 8 ok | 509 tok/s |
| 0.93, production: two servers behind LiteLLM, default `medium` | 16 | **16 ok**, in 55 s | 1,034 tok/s |

Every tool call in every run was valid, also on the 201k-token conversation. The request that
ran to `max_tokens` was the same one each time: a 19k-token coding request that sends `xhigh`
into a loop; the thinking budget ended it.

## Several levels on one server

A request's own `reasoning_effort` decides its level (the image patches SGLang for it; see
[settings.md](settings.md#reasoning-effort)). Eight requests at once, one short prompt:
`medium` and no level 305–521 reasoning tokens, `xhigh` 2,256 and 6,497.

## Retrying a failed answer

We gave failed `OcrTools.ocr` answers back to the model with the linter and test output and
asked for a fixed version, up a ladder: `medium` → `xhigh` → a larger hosted model (DeepSeek
V4.1 Flash).

| Start | After `medium` retry | After `xhigh` retry | After the larger model |
|---|---|---|---|
| 4 failed tests | 5 | 4 | — (request timed out) |
| 7 failed tests | 2 | 8 | — (request timed out) |
| 8 failed tests | 5 | 3 | 3 |
| DeepSeek's own first answer: 6 | — | — | 2 (its own retry) |

Most retries improved the answer, none fixed it, and a retry can also make it worse: the remaining failures came from the fact the
prompt did not give (see [The benchmark](#the-benchmark)). A `medium` retry took 18–45 s.

## Agent turns: reusing the conversation's tokens (v1.1.0)

Every agent turn resends the whole conversation, so the server tokenizes the same history again on every call: the
model's tokenizer takes 230–270 ms for 150k tokens, on the CPU, before prefill starts. Since v1.1.0 the image keeps
the tokens of earlier prompts and tokenizes only the text after the last complete message they share
(`SGLANG_PREFIX_TOKENIZE`, see [settings](settings.md#the-image-s-own-settings)).

Same GPU and cache, one request at a time; a turn is a 120k-token cached history plus a short new message:

| | v1.0.0 | v1.1.0 |
|---|---|---|
| Time to first token, later turns | 0.476 / 0.468 / 0.478 s | **0.220 / 0.218 / 0.204 s** |
| Time to first token, cold 100k prompt | 9.0–9.6 s | 8.9–9.8 s (nothing to reuse) |
| Decode, one request / eight together | 248 / 866 tok/s | 259 / 875 tok/s (no change) |
| Tool call, code edits | ok, 5 of 5 correct | ok, 5 of 5 correct |

Tokenizing alone, offline on the same tokenizer and chat template: 228–272 ms per 150k-token turn without reuse,
15–18 ms with it. The prompt is cut only right after `<|im_end|>`; the tokenizer never merges across a special
token, so the reused tokens are exactly those of a full tokenization. `tests/test_prefix_tokenize.py` checks this
over 64 turns of interleaved conversations with tools, tool results, reasoning, non-ASCII text and a literal
`<|im_end|>` inside a message (0 differences), and a server run with `SGLANG_PREFIX_TOKENIZE_VERIFY=1`, which
tokenizes every prompt both ways and compares, logged none either.

## What did not help

| Tried | Result | Why |
|---|---|---|
| Public H4 draft head (`aiueo52`'s MTP replacement) on pennyroyal | +5 % speed (acceptance 2.60 against 2.55); 2 of 5 calls failed (one stopped with no answer, one ran to `max_tokens`); 1 of 5 tasks passed | The head was trained on another checkpoint's outputs; our uncensored checkpoint drafts differently. |
| `k=16` active experts with token alpha, pennyroyal | slower per request (129–145 tok/s), 2 of 5 tasks passed, 1 of 5 ran to `max_tokens` | More experts per token cost decode time and did not improve the answers of this model. |
| ThinkGuard DRY loop breaker | no call ran to `max_tokens`, but 3 of 25 returned an empty answer; no more tasks passed | See [settings.md](settings.md#loops-in-thinking). |
| Upstream memory fraction 0.96, and 0.94 | the server crashed (CUDA out of memory) on long prompts | See [settings.md](settings.md#memory). |

## Not tested

- Editions other than `normal` (`super`, `hyper`, `hyperpro`, `hyperloop`, `pro`).
- A draft head trained on this checkpoint's own outputs (Hyperburst documents how; its author
  reports +12–21 % from a head trained for the target model). It needs one GPU for 3–5 hours.
- Token maps built from this checkpoint's outputs (CPU only; a few per cent at most).
- Prompt-lookup decoding v2 (`SGLANG_HYBRID_PLD_V2=1`).
- The per-request thinking budget `custom_params.thinking_budget` together with MTP.
