"""Reuse token ids of an already-tokenized prompt prefix (agent conversations resend their whole history).

An agent sends the full conversation on every turn, so the rendered chat prompt of turn N+1 starts with the rendered
prompt of turn N up to (at least) the end of its last complete message. Tokenizing 150k tokens costs ~230 ms on the
Qwen3.8 tokenizer; this cache tokenizes only the new tail.

Exactness: the prompt is cut only directly after a message-end special token (<|im_end|> for ChatML templates).
Hugging Face tokenizers split the input on added special tokens before any pre-tokenization or BPE merge, so
encode(prefix + tail) == encode(prefix) + encode(tail, add_special_tokens=False) when prefix ends with such a token.
SGLANG_PREFIX_TOKENIZE_VERIFY=1 additionally encodes the whole prompt and compares (testing only; logs mismatches
and returns the full encoding).

Env: SGLANG_PREFIX_TOKENIZE (default 1), SGLANG_PREFIX_TOKENIZE_MAX_CHARS (cache budget, default 64M characters),
SGLANG_PREFIX_TOKENIZE_MIN_CHARS (prompts shorter than this are encoded directly, default 20000).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from array import array
from collections import OrderedDict

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_PREFIX_TOKENIZE", "1") == "1"
VERIFY = os.environ.get("SGLANG_PREFIX_TOKENIZE_VERIFY", "0") == "1"
MAX_CHARS = int(os.environ.get("SGLANG_PREFIX_TOKENIZE_MAX_CHARS", str(64 * 1024 * 1024)))
MIN_CHARS = int(os.environ.get("SGLANG_PREFIX_TOKENIZE_MIN_CHARS", "20000"))
HEAD_CHARS = 4096  # entries are bucketed by the hash of the prompt head (system prompt + tools)


class _Entry:
    __slots__ = ("text", "ids", "cuts")

    def __init__(self, text, ids, cuts):
        self.text = text  # full rendered prompt
        self.ids = ids  # array('i') of its token ids
        self.cuts = cuts  # [(char_end, token_end)] after each message-end token, ascending


class PrefixTokenizer:
    def __init__(self, tokenizer, end_token="<|im_end|>"):
        self.tokenizer = tokenizer
        self.end_token = end_token
        self.end_id = tokenizer.convert_tokens_to_ids(end_token)
        self.ok = isinstance(self.end_id, int) and self.end_id >= 0 and \
            tokenizer.convert_ids_to_tokens(self.end_id) == end_token
        # Tokenizers that add no BOS/EOS (Qwen) give the same ids with or without add_special_tokens.
        probe = "a b"
        self.adds_specials = tokenizer.encode(probe) != tokenizer.encode(probe, add_special_tokens=False)
        self.entries = OrderedDict()  # key -> _Entry, LRU order
        self.chars = 0
        self.lock = threading.Lock()
        self.stats = {"calls": 0, "hits": 0, "reused_tokens": 0, "new_tokens": 0, "mismatch": 0}
        if not self.ok:
            logger.warning("prefix tokenize disabled: %r is not a single special token", end_token)

    def _cuts(self, text, ids):
        chars = []
        pos = text.find(self.end_token)
        while pos >= 0:
            chars.append(pos + len(self.end_token))
            pos = text.find(self.end_token, pos + 1)
        toks = [i + 1 for i, t in enumerate(ids) if t == self.end_id]
        if len(chars) != len(toks):
            return []  # literal marker text that did not tokenize as the special token: no safe cuts
        return list(zip(chars, toks))

    @staticmethod
    def _best_cut(entry, text):
        """Largest cut whose prefix equals the new text's prefix (prefix equality is monotone in the cut)."""
        cuts = entry.cuts
        lo, hi, best = 0, len(cuts) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            c, _ = cuts[mid]
            if c <= len(text) and text[:c] == entry.text[:c]:
                best, lo = cuts[mid], mid + 1
            else:
                hi = mid - 1
        return best

    def encode(self, text, **kwargs):
        tok = self.tokenizer
        if not (ENABLED and self.ok) or len(text) < MIN_CHARS or set(kwargs) - {"add_special_tokens"} or (
                kwargs.get("add_special_tokens", True) and self.adds_specials):
            # A tokenizer that adds BOS/EOS would add them around each piece: encode whole.
            return tok.encode(text, **kwargs)
        t0 = time.perf_counter()
        head = hashlib.blake2b(text[:HEAD_CHARS].encode("utf-8", "surrogatepass"), digest_size=8).digest()
        with self.lock:
            candidates = [e for k, e in self.entries.items() if k[0] == head]
        best, best_entry = None, None
        for e in candidates:
            cut = self._best_cut(e, text)
            if cut and (best is None or cut[0] > best[0]):
                best, best_entry = cut, e
        if best:
            c, n = best
            ids = list(best_entry.ids[:n]) + tok.encode(text[c:], add_special_tokens=False)
        else:
            ids = tok.encode(text, **kwargs)
        if VERIFY:
            full = tok.encode(text, **kwargs)
            if full != ids:
                self.stats["mismatch"] += 1
                logger.warning("prefix tokenize mismatch: %d vs %d tokens; using full encoding", len(ids), len(full))
                ids = full
        cuts = self._cuts(text, ids)
        key = (head, hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest())
        with self.lock:
            self.stats["calls"] += 1
            if best:
                self.stats["hits"] += 1
                self.stats["reused_tokens"] += best[1]
                self.stats["new_tokens"] += len(ids) - best[1]
            else:
                self.stats["new_tokens"] += len(ids)
            if cuts and key not in self.entries:
                self.entries[key] = _Entry(text, array("i", ids), cuts)
                self.chars += len(text)
                # a newer turn of the same conversation supersedes the older entry it extends
                if best_entry is not None and best[0] >= len(best_entry.text) - 64:
                    for k, e in list(self.entries.items()):
                        if e is best_entry:
                            del self.entries[k]
                            self.chars -= len(e.text)
                            break
            elif key in self.entries:
                self.entries.move_to_end(key)
            while self.chars > MAX_CHARS and self.entries:
                _, e = self.entries.popitem(last=False)
                self.chars -= len(e.text)
            if self.stats["calls"] % 200 == 0:
                logger.info("prefix tokenize stats %s entries=%d chars=%d", self.stats, len(self.entries), self.chars)
        logger.debug("prefix tokenize %d tokens (%s) in %.1f ms", len(ids),
                     "reused %d" % best[1] if best else "miss", (time.perf_counter() - t0) * 1e3)
        return ids


_instances = {}


def prefix_encode(tokenizer, text, **kwargs):
    """Drop-in for tokenizer.encode(text, **kwargs) on rendered chat prompts."""
    pt = _instances.get(id(tokenizer))
    if pt is None:
        pt = _instances[id(tokenizer)] = PrefixTokenizer(tokenizer)
    return pt.encode(text, **kwargs)
