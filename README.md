# Qwen3.8-Flash-Next on RTX PRO 6000 with Hyperburst

A production Docker image that serves **Qwen3.8-Flash-Next (NVFP4)** on one **NVIDIA RTX PRO
6000 Blackwell** (SM120, 96 GB) with
[Hyperburst](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast), aiueo52's
SGLang fork tuned for exactly this model and GPU. It is an OpenAI-compatible server with an API
key, a fixed model name, a health check and settings that held up under a real agent workload,
built on [jpezzulli's pennyroyal image](https://github.com/jpezzulli/sglang-rtxpro6000). It runs
in production on two GPUs behind a LiteLLM proxy.

Measured on the same GPU, model and prompts as the pennyroyal image (details in
[docs/results.md](docs/results.md)):

| | pennyroyal | This image |
|---|---|---|
| Decode speed, one request at a time | 154–178 tok/s | **298–326 tok/s** |
| Five coding tasks, one at a time (`xhigh`) | 842 s | **529 s** |
| Eight requests at once, together | — | **721–738 tok/s** |
| Two servers behind a proxy, 16 long agent requests at once | — | **1,034 tok/s, 16 of 16 valid** |
| Coding tasks passed (`xhigh`) | 2 of 5 | 3 of 5 (47 % over 45 answers) |

The speed comes from kernels, CUDA graphs and better speculative decoding. The `normal` edition
used here keeps Hyperburst's output-changing approximations off and verifies speculative tokens
exactly, but it is what upstream calls a "strict non-degrading FP8 baseline": it runs the dense
layers in FP8, so the outputs are not bit-identical to pennyroyal's. The quality checks found no
difference beyond normal sampling variation.

What this image adds to Hyperburst, and why:

| | Why |
|---|---|
| **Per-request thinking level**, default `medium` | `medium` is about 10× faster per task at close quality; a request asks for `xhigh` when it needs it. Stock SGLang lets the server default overwrite the request's level; the image patches that. |
| **Thinking budget 131,072 tokens** (strict thinking) | Ends the runaway thinking loops `xhigh` falls into about once in 10–15 calls. Budgets of 16k–128k passed the same tasks; 32k and 16k broke one answer in ten, 64k and 128k none. |
| **524,288-token context** (YaRN, as pennyroyal) | Hyperburst serves the native 262,144 unless told; the image sets the longer window and keeps its memory share at 0.93. |
| **Memory fraction 0.93** | Upstream's 0.96, and 0.94, crashed the server on long prompts. |
| **Prefill in 4,096-token chunks**, 8,192 per batch (as pennyroyal) | Hyperburst's 8,192 and 16,384 crashed both servers under several long agent prompts at once. |
| **8 requests at once** | Highest total throughput for an agent workload. |
| **Reuses the tokens of the conversation so far** (v1.1.0) | An agent resends its whole history on every turn, and tokenizing a 150k-token prompt takes about 0.25 s of CPU before the GPU starts. The image keeps the tokens of earlier prompts and tokenizes only the new part. Time to first token of a turn on a 120k cached history: 0.47 s → 0.21 s. The tokens are exactly the same as before. |
| **Working `/v1/responses`** for text-only requests | Hyperburst's Responses endpoint fails every request without an image ("texts cannot be empty"); the image patches it. Chat Completions was not affected. |
| API key, model name, `0.0.0.0` | Hyperburst's launcher binds `127.0.0.1` with no key. |
| Four build fixes | The fork does not build on the base image as it is; see [troubleshooting](docs/troubleshooting.md#build). |

- [Install from scratch](docs/install.md): driver, Docker, model download, build, first start, checks
- [Settings](docs/settings.md): every setting, what it does, and why it has this value
- [Results](docs/results.md): speed, quality, several at once, long agent prompts, retries, what did not help
- [Production](docs/production.md): health, drain, replacing a running server, retry ladder
- [Troubleshooting](docs/troubleshooting.md): every error we hit, its cause and fix
- [Benchmark scripts](bench/)
- [Changelog](CHANGELOG.md)

## Quick start

You need an RTX PRO 6000 Blackwell, the NVIDIA driver (595 series), Docker with the NVIDIA
Container Toolkit, and about 135 GB for the model. [docs/install.md](docs/install.md) covers
each step from an empty server.

```bash
hf download jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4 \
  --revision f24d2b68ff2814f24455ae86717be276619b5664 \
  --local-dir /srv/models/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4

git clone https://github.com/jwillberg/qwen3.8-flash-next-rtxpro6000-hyperburst.git
cd qwen3.8-flash-next-rtxpro6000-hyperburst
docker build -t qwen3.8-flash-next-hyperburst:v1.1.0 .

cp .env.example .env      # set HB_API_KEY (openssl rand -hex 32), HB_MODEL_DIR, HB_GPU
mkdir -p /srv/hyperburst-cache && sudo chown 1000:1000 /srv/hyperburst-cache
docker compose up -d
docker compose logs -f    # ready at "Application startup complete"
```

**The first start compiles kernels and CUDA graphs: about 16 minutes.** They stay in the cache
folder, and later starts take under a minute.

## Use

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Authorization: Bearer $HB_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "qwen3.8-flash-next", "max_tokens": 150000, "reasoning_effort": "xhigh",
       "messages": [{"role": "user", "content": "Write a Python function that merges two sorted lists."}]}'
```

The reasoning comes back in `reasoning_content`, the answer in `content`; tool calls work in the
OpenAI format. Things to know:

- **Thinking level per request:** `"reasoning_effort": "medium"` (the default), `"xhigh"` or
  `"low"`. There is no `high`. See [settings](docs/settings.md#reasoning-effort).
- **Give long tasks room.** At `xhigh` a coding task often thinks 20k–30k tokens. Set
  `max_tokens` accordingly, and treat `finish_reason=length`, an empty answer with no tool calls,
  or an answer that fails its checks as a failed call to retry, at `xhigh` if the first try was
  `medium`.
- **Temperature 1.0** (the model's default) was used in every test.

## What was tested

Everything was measured on RTX PRO 6000 cards with the checkpoint above: coding tasks from a
real agent workload checked by their project's 464 tests, one and several requests at once, and
recorded agent conversations of 14k–201k tokens with tool calls, alone and in production behind
a proxy. What helped, what did not, and why: [docs/results.md](docs/results.md) and
[docs/settings.md](docs/settings.md). The scripts are in [bench/](bench/); the prompts are
private code and not included.

## Credits and license

- [aiueo52/sglang-rtxpro6000](https://github.com/aiueo52/sglang-rtxpro6000) (Hyperburst): the
  engine. Its documentation is at
  [aiueo52/hyperburst-rtxpro6000](https://github.com/aiueo52/hyperburst-rtxpro6000).
- [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) (pennyroyal):
  the base image and its toolchain, and the NVFP4 conversion of the model.
- [OrcaRouter](https://huggingface.co/OrcaRouter/Qwen3.8-Flash-Next-Uncensored) and
  [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next): the model.
- [SGLang](https://github.com/sgl-project/sglang) and
  [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

This repository is Apache-2.0 licensed, like Hyperburst and SGLang. Model weights are not part of
it and have their own licenses (the checkpoint above: Qwen Community License 1.0).
