from __future__ import annotations
from typing import Dict, List, Tuple
import os, math, random

from .tokenize import tokenize, Vocab, detokenize_ids
from .hashing import build_prefix_hash, span_hash
from .model_io import load_artifacts, build_hash_index

MASK64 = (1 << 64) - 1

def softmax(scores: List[float], temperature: float) -> List[float]:
    if not scores:
        return []
    t = max(temperature, 1e-6)
    m = max(scores)
    exps = [math.exp((s - m) / t) for s in scores]
    z = sum(exps)
    if z <= 0:
        return [1.0 / len(scores)] * len(scores)
    return [e / z for e in exps]

def generate(
    artifacts_root: str,
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.9,
    top_k: int = 80,
    seed: int = 42,
    repeat_window: int = 48,
    repeat_penalty: float = 1.6,
    trigram_penalty: float = 2.8,
    decision_temperature: float = 1.0,
) -> str:
    """
    Frequency-only generation with meta-frequency decisions.

    - Model stores numeric metrics and next-token frequency tables (token IDs).
    - Tokens as strings exist only in tokenizer.
    - Instead of a fixed "longest suffix" rule, we learn a decision policy
      P(choose_length | state) purely from frequency of successful choices in the corpus.

    State used (generic, still frequency only):
      state_key = f"{last_token_id}|{mask}"
      mask is a bitmask of available suffix metric lengths.
    """
    model_dir = os.path.join(artifacts_root, "model") if os.path.isdir(os.path.join(artifacts_root, "model")) else artifacts_root
    tokenizer_dir = os.path.join(artifacts_root, "tokenizer") if os.path.isdir(os.path.join(artifacts_root, "tokenizer")) else os.path.join(os.path.dirname(model_dir), "tokenizer")

    vocab = Vocab.load(tokenizer_dir)
    config, metrics, next_counts, unigram_counts, decision_counts = load_artifacts(model_dir)
    idx = build_hash_index(metrics)
    hash_base = int(config.get("hash_base", 1469598103934665603))
    max_len = int(config.get("max_len", 32))
    decision_max_len_for_mask = int(config.get("decision_max_len_for_mask", max_len))

    rng = random.Random(seed)
    out = vocab.encode(tokenize(prompt))
    if not out:
        if unigram_counts:
            out = [int(max(unigram_counts.items(), key=lambda x: x[1])[0])]
        else:
            out = [0]

    # repetition state (token IDs)
    recent = out[-repeat_window:] if repeat_window and repeat_window > 0 else []
    recent_counts: Dict[int, int] = {}
    for t in recent:
        recent_counts[t] = recent_counts.get(t, 0) + 1

    seen_trigrams = set()
    if len(out) >= 3:
        for i in range(len(out) - 2):
            seen_trigrams.add((out[i], out[i+1], out[i+2]))

    def length_mask(lengths: List[int]) -> int:
        m = 0
        for L in lengths:
            if 1 <= L <= decision_max_len_for_mask:
                m |= (1 << (L - 1))
        return m

    def pick_from_counts(counts: Dict[str, int], temp: float) -> str:
        items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        if top_k and top_k > 0:
            items = items[:top_k]
        toks = []
        scores = []
        for k, c in items:
            toks.append(k)
            scores.append(math.log(int(c) + 1))
        probs = softmax(scores, temperature=max(temp, 1e-6))
        r = rng.random()
        acc = 0.0
        for tok, p in zip(toks, probs):
            acc += p
            if r <= acc:
                return tok
        return toks[-1]

    def pick_next_token(counts: Dict[str, int]) -> int:
        items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        if top_k and top_k > 0:
            items = items[:top_k]

        prev2 = out[-2] if len(out) >= 2 else None
        prev1 = out[-1] if len(out) >= 1 else None

        toks: List[int] = []
        scores: List[float] = []
        for tid_s, c in items:
            tid = int(tid_s)
            s = math.log(int(c) + 1)

            rc = recent_counts.get(tid, 0)
            if rc > 0 and repeat_penalty > 0:
                s -= repeat_penalty * math.log(1 + rc)

            if trigram_penalty > 0 and prev2 is not None and prev1 is not None:
                if (prev2, prev1, tid) in seen_trigrams:
                    s -= trigram_penalty

            toks.append(tid)
            scores.append(s)

        probs = softmax(scores, temperature=temperature)
        r = rng.random()
        acc = 0.0
        for tid, p in zip(toks, probs):
            acc += p
            if r <= acc:
                return tid
        return toks[-1]

    unigram_fallback = unigram_counts

    for _ in range(max_new_tokens):
        H, P = build_prefix_hash(out, base=hash_base)

        # collect available suffix mids by length (only those that exist)
        avail: Dict[int, int] = {}
        max_ctx = min(max_len, len(out))
        for L in range(1, max_ctx + 1):
            if L == 1:
                h = (out[-1] + 1) & MASK64
            else:
                l = len(out) - L
                r = len(out)
                h = span_hash(H, P, l, r)
            mid = idx.get((L, int(h)))
            if mid is not None and next_counts.get(str(mid)):
                avail[L] = mid

        # if nothing, fallback to unigram
        if not avail:
            nxt = pick_next_token(unigram_fallback)
            out.append(nxt)
        else:
            mask = length_mask(list(avail.keys()))
            state_key = f"{out[-1]}|{mask}"

            # choose length using meta-frequency (decision_counts)
            dec = decision_counts.get(state_key)
            chosen_L = None
            if dec:
                chosen_L = int(pick_from_counts(dec, temp=decision_temperature))
                if chosen_L not in avail:
                    chosen_L = None

            if chosen_L is None:
                # fallback: prefer longest available (still deterministic baseline)
                chosen_L = max(avail.keys())

            mid = avail[chosen_L]
            nc = next_counts.get(str(mid)) or unigram_fallback
            nxt = pick_next_token(nc)
            out.append(nxt)

        # update repetition state
        nxt = out[-1]
        if repeat_window and repeat_window > 0:
            recent.append(nxt)
            recent_counts[nxt] = recent_counts.get(nxt, 0) + 1
            if len(recent) > repeat_window:
                old = recent.pop(0)
                recent_counts[old] -= 1
                if recent_counts[old] <= 0:
                    del recent_counts[old]

        if len(out) >= 3:
            seen_trigrams.add((out[-3], out[-2], out[-1]))

    return detokenize_ids(vocab, out)
