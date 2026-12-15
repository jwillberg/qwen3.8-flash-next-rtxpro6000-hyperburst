# Troubleshooting

Every problem below happened while this image was being built and qualified. Each entry gives
the message you see, the cause, and what the image does about it.

## Build

### `flashinfer-jit-cache version (0.7.5.post1+cu130) does not match flashinfer version (0.6.17)`

**Cause.** The pennyroyal base image ships FlashInfer 0.7.5 with its precompiled kernel package
(`flashinfer-jit-cache`, `flashinfer-jit-cache-sm120f`). Hyperburst needs FlashInfer 0.6.17 plus
its own overlays. FlashInfer checks at import time that the kernel cache matches its own version,
and refuses to start.

**Fix in the image.** Step 2 of the Dockerfile uninstalls both kernel-cache packages and removes
the leftover `flashinfer_jit_cache` directory. FlashInfer 0.6.17 then compiles the kernels it
needs on the first start and keeps them in `/cache`.

### `unsupported GNU version! gcc versions later than 15 are not supported!`

**Cause.** nvcc 13.3 accepts gcc 15 at most. The base image (Fedora 44) defaults to gcc 16, and
SGLang's kernel JIT compiles with the default compiler.

**Fix in the image.** Step 3 points the fork's launcher (`serve-local.sh`) at `gcc-15`/`g++-15`,
which the base image already has. The upstream build guide pins gcc 15 for the same reason.

### `fatal error: sanitizer/asan_interface.h: No such file or directory`

**Cause.** FlashInfer's fused MoE kernels include this header (declarations only). Fedora's
`gcc15` package does not ship the sanitizer headers; gcc 16 does.

**Fix in the image.** Step 4 copies gcc 16's `sanitizer/` headers into gcc 15's include folder.
They are declarations only, so the copy is safe.

### `pip install --target ... Permission denied`

**Cause.** The base image runs as the unprivileged user `penny` (uid 1000).

**Fix in the image.** The build steps run as root and hand the folders back to `penny` at the end;
the server itself runs as `penny`.

### Version differences that are left as they are

Three packages in the base image are newer than the fork's `pyproject.toml` pins. They were
left unchanged, because the image passed every test in [results.md](results.md) with them:

| Package | In the image | Fork pin |
|---|---|---|
| `nvidia-cutlass-dsl` | 4.8.0 | 4.6.2 |
| `quack-kernels` | 0.6.5 | 0.6.4 |
| `humming-kernels` | 0.1.10 | 0.1.12 |

Python 3.12.13, CUDA 13.3, PyTorch 2.13.0, Triton 3.7.1, xgrammar 0.2.1, NIXL 1.4.0 and
sglang-kernel 0.4.6.post1 match the fork exactly.

## Start

### The first start takes a long time

The first start compiles FlashInfer, TileLang and SGLang kernels and captures CUDA graphs. On our
host the first start that reached "Application startup complete" took 16 minutes (earlier failed
attempts had already compiled part of the kernels, so count on more from an empty cache).
Everything lands in `/cache`: mount a volume there, and a later start with the same settings took
35–40 seconds. A different `CONC` value compiles its own graphs once.

A **rebuilt image compiles everything again**, even with a full `/cache`: the kernel builds use
ninja, which rebuilds when the source files in the image are newer than the compiled objects, and
a fresh `docker build` gives every source file a new time stamp. Plan the first start of every new
image as a cold start.

The first requests after a fresh start may also wait for a few runtime JIT compiles (sampling and
top-k modules). Warm the server up with one short request before measuring anything.

### Harmless warnings

- TileLang prints data-race warnings while it compiles its kernels.
- `RuntimeWarning` about the CP delta rule at start.

Neither one affects the output; every test in [results.md](results.md) ran with them in the log.

### `docker stop` hangs, or the container shows "PID is zombie, cannot be killed"

**Cause.** The launcher starts compiler and worker processes. Without an init process in the
container, the processes that exited are not reaped, and Docker waits for them.

**Fix.** Run the container with `--init` (the examples in the README do). Without it, the
container did exit by itself about a minute later.

## Requests

### A request's `reasoning_effort` has no effect (stock Hyperburst or SGLang)

**Cause.** SGLang merges the server's `--default-chat-template-kwargs` into each request after it
has moved the request's own `reasoning_effort` out of them, so the server's default level
overwrites the request's. Hyperburst's launcher sets `medium` there.

**Fix in the image.** Step 5 of the Dockerfile patches that merge: the default level goes only to
a request that names none. If the patch stops applying to a newer fork commit, the build fails
with "serving_chat.py changed upstream; review patch 5" instead of building an image whose levels
silently do nothing. The level names are `xhigh`, `medium` and `low`; there is no `high`.

### `/v1/responses` fails with `texts cannot be empty and tokenizer must be initialized` (stock Hyperburst)

Every Responses request without an image, video or audio fails: HTTP 400, or an error event in
the middle of a stream, which LiteLLM reports as "Response API in-stream error". The same request
to `/v1/chat/completions` works. Clients that speak the Responses API (Qwen Code with
`"wireApi": "responses"`, Codex) get no answers at all.

**Cause.** For a vision model the fork's chat endpoint no longer renders the prompt as text when a
request carries no media (`SGLANG_CHAT_SKIP_VLM_TEXT_ROUNDTRIP`, on by default); it sends the token
ids. The Responses endpoint builds its prompt with the same code but still sends the text, which
is now empty. pennyroyal's SGLang always rendered the text, so it did not have the error.

**Fix in the image.** Step 6 of the Dockerfile patches the Responses endpoint to send the token ids
whenever the text was skipped. If the patch stops applying to a newer fork commit, the build fails
with "serving_responses.py changed upstream; review patch 6". On stock Hyperburst, start the
server with `SGLANG_CHAT_SKIP_VLM_TEXT_ROUNDTRIP=0` instead.

### A reply stops at `max_tokens` without an answer, or ends with no answer at all

**Cause.** At `xhigh`, Qwen3.8-Flash-Next sometimes keeps thinking in a long loop, repeating
earlier reasoning, until it reaches `max_tokens`. This is the model's behaviour; it happened on
the pennyroyal engine and on Hyperburst alike, and Hyperburst's author reports the same in
long-form tests.

**What the image does.** The thinking budget (`HB_MAX_THINK_TOKENS`, 131,072 by default) ends
the thinking and makes the model answer; see [settings.md](settings.md#thinking-budget). About
one answer in ten that hits the budget keeps thinking in its answer text instead.

**What to do.** Give long tasks a generous `max_tokens`, check `finish_reason`, and retry an
answer that came back with `length`, with no content or that fails its checks, at `xhigh` if
the first try was `medium`.

### The server stops with `torch.OutOfMemoryError` and every request gets HTTP 500

**Cause.** A long prompt's prefill needed more working memory than the GPU had left. Upstream's
`WA_MEM_FRACTION` 0.96, and 0.94, leave too little; so does another process that allocates memory
on the same GPU after the server started.

Several long prompts prefilled at once need more as well: 8,192-token chunks and 16,384-token
prefill batches crashed under 7,000–10,000-token agent prompts.

**What to do.** Keep the image's 0.93, its 4,096-token chunks (`FLASH_NEXT_CHUNK`) and 8,192-token
prefill batches (`HB_MAX_PREFILL_TOKENS`), keep the GPU to this server, or lower the fraction by
what the other process needs. See [settings.md](settings.md#memory). The container restarts
by itself (`restart: unless-stopped`); the requests that were open are lost.
