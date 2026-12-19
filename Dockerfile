# Hyperburst (aiueo52/sglang-rtxpro6000, branch flash-next-fast) as a Docker image for
# Qwen3.8-Flash-Next NVFP4 on one RTX PRO 6000 Blackwell (SM120).
#
# The base is jpezzulli's pennyroyal image: it already has the CUDA 13.3 toolkit, PyTorch
# 2.13.0+cu130, Python 3.12.13 and the SGLang kernel packages the fork was built against. Its
# venv stays as it is, except for the four changes marked below. The fork's own launcher
# (serve-fast.sh) puts the fork source and its assembled FlashInfer 0.6.17 tree first on
# PYTHONPATH, so the base image's SGLang and FlashInfer 0.7.5 are not used.
#
# Build:  docker build -t qwen3.8-flash-next-hyperburst:<version> .
FROM ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:2854461ec0bcac5d319524d5222d2b552bc9cbfab7a2cacbf767fa780312ba0e

ARG HYPERBURST_REPO=https://github.com/aiueo52/sglang-rtxpro6000.git
# v6 release (2026-12-09), the newest commit of flash-next-fast when this image was qualified.
ARG HYPERBURST_COMMIT=31d982ca5e5252ea49348dabae8688f663aa30fb
ARG BASE_USER=penny

USER root
RUN git clone --quiet --filter=blob:none --no-checkout "$HYPERBURST_REPO" /opt/hyperburst \
 && git -C /opt/hyperburst checkout --quiet "$HYPERBURST_COMMIT" \
 && rm -rf /opt/hyperburst/.git

# 1. FlashInfer 0.6.17 in its own folder, assembled with the fork's overlays into
#    /opt/hyperburst/flashinfer-vt (normal) and flashinfer-vtoea (hyper pro). It checks every
#    file against the package's RECORD hashes and the fork's MANIFEST.json.
RUN /opt/pennyroyal/.venv/bin/python -m pip install --quiet --no-deps \
      --target /opt/flashinfer-0.6.17 flashinfer-python==0.6.17 \
 && cd /opt/hyperburst \
 && /opt/pennyroyal/.venv/bin/python tools/assemble_flashinfer.py --site-packages /opt/flashinfer-0.6.17

# 2. The base image ships precompiled FlashInfer 0.7.5 kernels (flashinfer-jit-cache). FlashInfer
#    0.6.17 refuses to start next to them ("flashinfer-jit-cache version (0.7.5.post1+cu130) does
#    not match flashinfer version (0.6.17)"), so they go; 0.6.17 compiles its own on first start.
RUN /opt/pennyroyal/.venv/bin/python -m pip uninstall --quiet -y \
      flashinfer-jit-cache flashinfer-jit-cache-sm120f \
 && rm -rf /opt/pennyroyal/.venv/lib/python3.12/site-packages/flashinfer_jit_cache

# 3. nvcc 13.3 accepts gcc 15 at most; the image's default gcc is 16. The upstream BUILD.md pins
#    gcc 15 too, and the image has it, so the launcher uses it.
RUN sed -i 's|^export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++$|export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDAHOSTCXX=/usr/bin/g++-15|' \
      /opt/hyperburst/serve-local.sh \
 && grep -q 'CUDAHOSTCXX=/usr/bin/g++-15' /opt/hyperburst/serve-local.sh

# 4. Fedora's gcc15 package has no sanitizer headers, and FlashInfer's MoE kernels include
#    sanitizer/asan_interface.h (declarations only). gcc 16's copy is used.
RUN cp -rn /usr/lib/gcc/x86_64-redhat-linux/16/include/sanitizer /usr/lib/gcc/x86_64-redhat-linux/15/include/

# 5. A request's own thinking level wins over the server default. SGLang merges the server's
#    --default-chat-template-kwargs into the request's after it has moved the request's
#    reasoning_effort out of them, so the default reasoning_effort used to overwrite the request's.
#    Now the default level is added only to a request that names none.
RUN /opt/pennyroyal/.venv/bin/python - <<'PATCH'
from pathlib import Path
path = Path("/opt/hyperburst/python/sglang/srt/entrypoints/openai/serving_chat.py")
source = path.read_text()
old = """            for k, v in self.default_chat_template_kwargs.items():
                ctk.setdefault(k, v)
"""
new = """            for k, v in self.default_chat_template_kwargs.items():
                if k == "reasoning_effort" and request.reasoning_effort is not None:
                    continue  # the request named its own level
                ctk.setdefault(k, v)
"""
assert source.count(old) == 1, "serving_chat.py changed upstream; review patch 5"
path.write_text(source.replace(old, new))
PATCH

# 6. /v1/responses answers text-only requests. For a vision model the fork's chat endpoint skips
#    rendering the prompt as text when a request carries no image, video or audio
#    (SGLANG_CHAT_SKIP_VLM_TEXT_ROUNDTRIP, on by default) and sends the token ids instead. The
#    Responses endpoint was not changed with it and still sent the text, now empty, so every
#    text-only request failed with "texts cannot be empty and tokenizer must be initialized".
#    Now it sends the token ids whenever the text was skipped.
RUN /opt/pennyroyal/.venv/bin/python - <<'PATCH'
from pathlib import Path
path = Path("/opt/hyperburst/python/sglang/srt/entrypoints/openai/serving_responses.py")
source = path.read_text()
old = """        if is_multimodal:
            request_prompts = [processed_messages.prompt]
            engine_prompts = [processed_messages.prompt]
"""
new = """        if is_multimodal and processed_messages.prompt:
            request_prompts = [processed_messages.prompt]
            engine_prompts = [processed_messages.prompt]
"""
assert source.count(old) == 1, "serving_responses.py changed upstream; review patch 6"
path.write_text(source.replace(old, new))
PATCH

# 7. Reuse the token ids of an already-tokenized prompt prefix. An agent resends its whole history every turn, and
#    tokenizing a 150k-token prompt took 228-272 ms; with the cache, later turns took 15-18 ms. The prompt is cut only
#    right after <|im_end|> (special tokens are never merged across), so the ids are exactly the full encoding's
#    (0 mismatches over 64 test turns, tests/test_prefix_tokenize.py). SGLANG_PREFIX_TOKENIZE=0 turns it off.
COPY patches/prefix_tokenize.py /opt/hyperburst/python/sglang/srt/entrypoints/openai/prefix_tokenize.py
RUN /opt/pennyroyal/.venv/bin/python - <<'PATCH'
from pathlib import Path
path = Path("/opt/hyperburst/python/sglang/srt/entrypoints/openai/serving_chat.py")
source = path.read_text()
old = """prompt_ids = self.tokenizer_manager.tokenizer.encode(
                    rendered_prompt, **encode_kwargs
                )"""
new = """prompt_ids = prefix_encode(
                    self.tokenizer_manager.tokenizer, rendered_prompt, **encode_kwargs
                )"""
assert source.count(old) == 1, "serving_chat.py changed upstream; review patch 7"
source = source.replace(old, new)
imp = "from sglang.srt.entrypoints.openai.prefix_tokenize import prefix_encode\n"
first = source.index("\nimport ") + 1
path.write_text(source[:first] + imp + source[first:])
PATCH

COPY --chmod=755 serve.sh /usr/local/bin/hyperburst-serve
RUN mkdir -p /model /cache \
 && chown -R "$BASE_USER" /opt/hyperburst /opt/flashinfer-0.6.17 /cache
USER penny
# TARGET_MODEL: mount the checkpoint here (read-only). /cache: compiled kernels and runtime caches;
# mount a volume so only the first start compiles (about 30 min). The launcher derives its cache
# paths from XDG_CACHE_HOME.
ENV PATH=/opt/pennyroyal/.venv/bin:$PATH \
    PYTHON=/opt/pennyroyal/.venv/bin/python \
    TARGET_MODEL=/model \
    XDG_CACHE_HOME=/cache \
    HOME=/cache \
    FLASH_NEXT_EDITION=normal \
    CONC=8 \
    FLASH_NEXT_CHUNK=4096 \
    WA_MEM_FRACTION=0.93 \
    CONTEXT_LENGTH=524288 \
    WA_LONG_MEM_FRACTION=0.93 \
    DISPLAY_RESERVE_GB=0 \
    MAX_JOBS=6
WORKDIR /opt/hyperburst
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=10s --start-period=3600s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${HB_PORT:-8001}/health" >/dev/null || exit 1
ENTRYPOINT ["/usr/local/bin/hyperburst-serve"]
