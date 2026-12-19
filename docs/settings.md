# Settings

What each setting does, what this image uses, and why. The numbers come from
[results.md](results.md).

## The image's own settings

| Variable | Default | What it does |
|---|---|---|
| `HB_API_KEY` | empty | Required bearer token. Empty means no key: only for a server nobody else can reach. |
| `HB_SERVED_MODEL_NAME` | `qwen3.8-flash-next` | The model name in `/v1/models` and in requests. |
| `HB_REASONING_EFFORT` | `medium` | Thinking level of a request that names none: `medium`, `xhigh` or `low`. Empty: the chat template's own default, `xhigh`. A request's own level always wins. |
| `HB_MAX_THINK_TOKENS` | `131072` | Thinking budget per request; then the server ends the thinking and the model answers. `0` turns the limit off. Give requests a `max_tokens` above it (150,000), or a long thought ends at `max_tokens` instead. |
| `HB_MAX_PREFILL_TOKENS` | `8192` | Most prompt tokens prefilled in one batch, across requests. SGLang's default 16,384 ran out of GPU memory under several long prompts at once; see [Memory](#memory). |
| `HB_PORT` | `8001` | Port inside the container. |
| `SGLANG_PREFIX_TOKENIZE` | `1` | Reuse the tokens of earlier prompts and tokenize only the new part (v1.1.0). `0` turns it off. `SGLANG_PREFIX_TOKENIZE_MAX_CHARS` (64M characters) caps the kept prompts; prompts under `SGLANG_PREFIX_TOKENIZE_MIN_CHARS` (20,000) are tokenized whole. `SGLANG_PREFIX_TOKENIZE_VERIFY=1` also tokenizes whole and compares: for testing only. See [results](results.md#agent-turns-reusing-the-conversation-s-tokens-v1-1-0). |
| `HB_PROFILE` | `wa` | Hyperburst's launcher profile. `wa` is the multi-request profile; keep it. |

## Hyperburst settings this image sets

| Variable | Value | Why |
|---|---|---|
| `FLASH_NEXT_EDITION` | `normal` | The edition with no output-changing approximations on by default (see [Editions](#editions)). |
| `CONC` | `8` | Requests decoded at once. See [How many at once](#how-many-at-once). |
| `FLASH_NEXT_CHUNK` | `4096` | Prompt tokens per prefill chunk, as pennyroyal. Hyperburst uses 8192 at `CONC` above 1, which ran out of GPU memory under several long prompts at once; see [Memory](#memory). |
| `WA_MEM_FRACTION` | `0.93` | Share of GPU memory for weights and caches. Upstream's 0.96, and 0.94, crashed the server; see [Memory](#memory). |
| `CONTEXT_LENGTH` | `524288` | Longest request, prompt and answer together. Above the model's native 262,144 the launcher adds factor-2 YaRN, as pennyroyal does; see [Context length](#context-length). |
| `WA_LONG_MEM_FRACTION` | `0.93` | The memory share the launcher switches to when `CONTEXT_LENGTH` is above 262,144. Upstream's default is 0.96, which crashes; this keeps 0.93. |
| `TARGET_MODEL` | `/model` | Where the checkpoint is mounted. |
| `XDG_CACHE_HOME`, `HOME` | `/cache` | Compiled kernels and CUDA graphs go to the mounted cache. |
| `DISPLAY_RESERVE_GB` | `0` | The GPU drives no display. |
| `MAX_JOBS` | `6` | Parallel compile jobs on the first start. |

Every other Hyperburst variable keeps its upstream default; pass `-e NAME=value` to change one.
Hyperburst's own README lists them.

## Reasoning effort

The chat template of Qwen3.8-Flash-Next has three levels: `xhigh` (its default), `medium` and
`low`. An unknown level is an error; there is no `high`.

**Each request chooses its own level.** Send `"reasoning_effort": "xhigh"` (or
`"chat_template_kwargs": {"reasoning_effort": "xhigh"}`); a request that names none gets
`HB_REASONING_EFFORT`, `medium` by default. Both levels share the same GPU and the same batch,
so one server serves a fast first try and a deeper retry at once.

Stock SGLang does not allow this. It merges the server's `--default-chat-template-kwargs` into
the request after it has moved the request's own `reasoning_effort` out of them, so the server
default overwrites the request's level, and Hyperburst's launcher sets `medium` there. The image
patches that one merge (Dockerfile step 5): the default level is added only to a request that
names none. Measured on one prompt, eight requests at once (reasoning tokens per call):

| Request | Reasoning tokens |
|---|---|
| no level (server default `medium`) | 382, 466 |
| `reasoning_effort: medium` | 305, 506 |
| `chat_template_kwargs.reasoning_effort: medium` | 521, 405 |
| `reasoning_effort: low` | 502, 351 |
| `reasoning_effort: xhigh` | 2,256, 6,497 |

`low` and `medium` thought about as much on this short prompt.

Why `medium` is the default: on our coding benchmark `medium` writes about an eighth as many
tokens and finishes a task about 10× sooner, while the share of passed tasks was close (6 of 15
against 21 of 45 for `xhigh`, 40 % against 47 %; the samples are small, see
[results.md](results.md#the-benchmark)). `xhigh` also runs away in its thinking now and then
(see [Loops in thinking](#loops-in-thinking)). A client that needs the depth asks for it, for
instance when a `medium` answer fails its checks.

## Thinking budget

`HB_MAX_THINK_TOKENS` turns on SGLang's strict thinking (`--enable-strict-thinking` with
`SGLANG_MAX_THINK_TOKENS`): once a request has thought that many tokens, the grammar backend
allows only the tokens of `</think>`, and the model goes on with its answer. It works together
with MTP speculative decoding, because this fork applies the grammar's vocabulary mask to the
draft as well: a test with a 512-token budget returned exactly 513 reasoning tokens and a
complete answer, alone and eight at once, with speculative acceptance unchanged (3.5–4.6 tokens
per step).

The per-request alternative, `custom_params.thinking_budget`, is a logit processor, and
[SGLang issue 26330](https://github.com/sgl-project/sglang/issues/26330) reports that the
speculative path skips it. It was not tested here.

Measured on the coding benchmark, ten tasks eight at once at `xhigh`:

| Budget | Wall time | Together | Tasks passed | Ran to `max_tokens` | Broken answer |
|---|---|---|---|---|---|
| none | 462 s | 721 tok/s | 5 of 10 | 1 | 0 |
| 32,768 | 320 s | 738 tok/s | 5 of 10 | 0 | 1 |
| 16,384 | **278 s** | 644 tok/s | 5 of 10 | 0 | 1 |
| 65,536 | 468 s | 693 tok/s | 5 of 10 | 0 | 0 |
| 131,072 | 431 s | 715 tok/s | 5 of 10 | 0 | 0 |

The 65,536 and 131,072 runs sent `max_tokens` 16,384 above the budget (81,920 and 147,456);
the others sent 60,000. At 65,536 two answers thought up to the budget and still answered
correctly formed code; at 131,072 none reached it (the longest thought 67,000 tokens), and no
request fell into a loop in that run, so it shows the model with room rather than a runaway
cut short. A runaway at 131,072 would cost about 15 minutes at eight at once.

The budget did not cost quality, and a larger one did not add any: every budget passed the
same 5 of 10 (failed tests over the five failed answers: 26 at 65,536, 21 at 131,072). It
held even at 16,384, where 9 of 10 requests hit it, and it ended the runaways. A small budget
has a price: at 16,384 and 32,768, once in ten calls the model, cut off in mid-thought, went
on thinking in its answer (82,000 characters, a module that does not import). At 65,536 and
131,072 every answer was code. 131,072 is the default: it leaves the model's longest real
thoughts alone and still ends a runaway, at the cost of a longer wait when one happens.

## Context length

The model's native window is 262,144 tokens, and that is what Hyperburst serves unless told
otherwise. With `CONTEXT_LENGTH` above it, Hyperburst's `serve-local.sh` passes the same
factor-2 YaRN rope override pennyroyal uses (`original_max_position_embeddings` 262,144) and
allows the longer window, so the image serves 524,288 tokens.

Measured at 524,288 with `WA_LONG_MEM_FRACTION` 0.93: 741,696 KV tokens and 3.55 GB free after
start; a code hidden early in prompts of 94,513, 283,400 and 425,078 tokens was read back each
time (8, 24 and 28 s); the eight long agent prompts passed 8 of 8 at eight at once.

The KV cache holds one full 524k request plus smaller ones; more full-length requests wait in
the queue. Pennyroyal's cache is larger (1,265,408 tokens) because it keeps the dense layers in
NVFP4 (66.2 GB of weights against 71.5 GB here) and runs at 0.96.

## How many at once

`CONC` sets how many requests decode together (`--max-running-requests`) and selects the CUDA
graphs and the speculative-decoding tuning made for that batch size; it must be 1, 4, 6, 8, 16 or
32. Extra requests wait in a queue. Each value compiles its own graphs on its first start.

Ten coding tasks at `xhigh`, no thinking budget:

| Requests at once | Together | Per request | Wall time |
|---|---|---|---|
| 4 (`CONC=4`) | 616 tok/s | — | 505 s |
| 6 (`CONC=8`) | 697 tok/s | 131–151 tok/s | **396 s** |
| 8 (`CONC=8`) | **721 tok/s** | 120–141 tok/s | 462 s |

The total throughput rises up to eight at once, and each request slows down. Six at once
finished soonest only because no request ran away in that run: the wall time of a batch is set
by its longest request. `8` is the default because an agent system sends several requests at a
time; a single interactive user is served best by `CONC=4`.

## Memory

The launcher gives `WA_MEM_FRACTION` of the GPU to the weights, the KV cache and the
recurrent-state cache of the linear-attention layers; what is left is the working memory of a
forward pass. Prefilling a long prompt needs a lot of it.

| `WA_MEM_FRACTION` | `CONC` | Free after start | KV cache | Long prompts at once |
|---|---|---|---|---|
| 0.96 (upstream) | 4 | 1.06 GB | 1,171,584 tokens | **crashed** with 4 |
| 0.94 | 8 | 2.69–2.71 GB | 934,592 tokens | passed 8 of 8 once; **crashed** on its first requests after the next start |
| **0.93 (this image)** | 8 | 3.6–4.9 GB | 799,104–855,872 tokens | passed in every run (8 and 16 at once) |
| 0.92 | 8 | 9.81 GB | 368,000 tokens | passed 8 of 8 |

A crash is not limited to the request that ran out of memory: the scheduler raised
`torch.OutOfMemoryError` (in the linear-attention prefill at 0.96, in an attention prefill of a
1,430-token prompt at 0.94), the server shut itself down, and every open request got HTTP 500
and then "connection refused". 0.94 is on the edge; 0.93 held in every test, with room for three
full 262k-token contexts, or one 524k context and more, in its KV cache.

`CONC` matters as well: the launcher keeps five recurrent-state slots per concurrent request
(`WA_SLOTS = 5 × CONC`), and those come out of the same share, so a higher `CONC` leaves less KV
cache. The KV cache does not shrink smoothly with the fraction either: 0.92 leaves about 5 GB
more working memory than 0.93 and costs more than half of the KV cache.

**Prefill size counts too.** The working memory a prefill takes grows with the prompt tokens it
processes at once. With Hyperburst's 8,192-token chunks and SGLang's 16,384-token prefill batch,
an agent workload of several 7,000–10,000-token prompts at once crashed both servers within a
minute (`torch.OutOfMemoryError` in a linear-attention prefill, 144 MiB asked with 86 MiB
free), at 0.93 and with the same free memory at 262,144 and 524,288 context. The image prefills
in 4,096-token chunks, as pennyroyal did, and at most 8,192 tokens per batch; the KV cache and
the memory share stay as they were (741,120 tokens at 524,288 context).

**Other processes on the GPU count.** Anything that allocates GPU memory after the server has
started (a second service, a job that runs while the GPU is idle) comes out of the free memory
above, and a long prompt can then crash the server. Leave the GPU to this server, or lower the
fraction by what the other process needs.

## Editions

Hyperburst has several editions. This image is qualified only for `normal`:

| Edition | What it is | Status here |
|---|---|---|
| `normal` | FP8 dense layers and `lm_head`, NVFP4 experts, MTP speculative decoding; exact verification. | Tested, used. |
| `hyper`, `hyperpro` | Adds output-changing approximations (expert pruning, NVFP4 copies, OEA). | Not tested. |
| `hyperloop` | Looped-transformer adapters trained on another checkpoint (RadixArk), plus a think-length cap. | Not tested; the adapters are not trained for other checkpoints. |
| `pro` | Swaps in a different set of weights (ThinkingCap). | Not tested: it is a different model. |

## Loops in thinking

At `xhigh`, Qwen3.8-Flash-Next sometimes repeats its own reasoning until it reaches `max_tokens`:
without a thinking budget, about 1 in 10 to 1 in 15 calls of our coding benchmark. We saw it on
every engine, also on pennyroyal, and Hyperburst's author reports it in long-form tests too.

What it looks like: the model writes the code, then checks it point by point ("Potential issue:
…"; one runaway had 507 of them), rewrites the same function several times, and the share of
repeated lines grows in each later quarter of the thinking, until `max_tokens` cuts it off in
mid-sentence. The [thinking budget](#thinking-budget) ends it. `medium` did not run away in our
tests.

Hyperburst also has a loop breaker, ThinkGuard with DRY (`SGLANG_THINK_GUARD=1`). We tested it
with only the loop breaker on, because ThinkGuard by default also caps thinking at 1,280 tokens
and biases the model against "Wait"-style reflection, which would change `xhigh` itself:

```bash
-e SGLANG_THINK_GUARD=1 -e SGLANG_THINK_GUARD_MAX_BUDGET=0 \
-e SGLANG_THINK_GUARD_REFL_BIAS=0 -e SGLANG_THINK_GUARD_END_BOOST=0 \
-e SGLANG_THINK_GUARD_DRY_WINDOW=4096
```

Result over 25 calls: no call ran to `max_tokens`, but 3 ended their thinking in the middle of
writing code and returned no answer at all (`finish_reason=stop`, empty content), and the share
of answers that passed the tests did not improve (11 of 25). A reasoning model rewrites code it
already wrote while it thinks, and DRY punishes exactly that repetition. So this image leaves
ThinkGuard off and uses the thinking budget instead.

Whatever the settings, a client should treat `finish_reason=length` and an empty answer with no
tool calls as a failed call, and retry it, at `xhigh` if the first try was `medium`.
