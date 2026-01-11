from __future__ import annotations
from typing import Dict, List, Iterable, Any, Optional, Tuple
import os, json
from collections import Counter, defaultdict

from .tokenize import tokenize, Vocab
from .hashing import build_prefix_hash, span_hash
from .model_io import Metric, save_artifacts

MASK64 = (1 << 64) - 1

def read_jsonl_texts(path: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                yield obj["text"]

def build_frequency_loop(
    corpus_path: str,
    out_dir: str,
    tokenizer_dir: str,
    min_freq: int = 3,
    max_layers: int = 6,
    max_len: int = 32,
    max_new_metrics_per_layer: int = 20000,
    max_docs: Optional[int] = None,
    hash_base: int = 1469598103934665603,
    # decision state abstraction (still generic): use only a presence mask of lengths + last token id.
    decision_max_len_for_mask: int = 32,
) -> Dict[str, Any]:
    # tokenize corpus (strings) for vocab only
    token_lists: List[List[str]] = []
    docs = 0
    total_tokens = 0
    for text in read_jsonl_texts(corpus_path):
        docs += 1
        if max_docs is not None and docs > max_docs:
            break
        toks = tokenize(text)
        if toks:
            token_lists.append(toks)
            total_tokens += len(toks)

    if not token_lists:
        raise ValueError("Corpus produced no tokens.")

    vocab = Vocab.build(token_lists, min_freq=1)
    vocab.save(tokenizer_dir)

    corpus_ids: List[List[int]] = [vocab.encode(toks) for toks in token_lists]

    # Seed: unigram frequency over token IDs (single explicit metric)
    unigram = Counter()
    for ids in corpus_ids:
        unigram.update(ids)

    unigram_counts = {str(tid): int(f) for tid, f in unigram.items() if f >= min_freq}

    metrics: List[Metric] = []
    next_counts: Dict[str, Dict[str, int]] = {}

    # layer0 metrics: (len=1, h=tid+1, freq)
    layer0 = [(tid, f) for tid, f in unigram.items() if f >= min_freq]
    layer0.sort(key=lambda x: (-x[1], x[0]))

    idx_by_len_hash: Dict[Tuple[int,int], int] = {}
    mid = 0
    for tid, f in layer0:
        h = (int(tid) + 1) & MASK64
        metrics.append(Metric(mid=mid, layer=0, length=1, freq=int(f), h=int(h)))
        idx_by_len_hash[(1, int(h))] = mid
        next_counts[str(mid)] = {}
        mid += 1

    # next token counts for layer0
    for ids in corpus_ids:
        for i in range(len(ids) - 1):
            h = (int(ids[i]) + 1) & MASK64
            m0 = idx_by_len_hash.get((1, int(h)))
            if m0 is None:
                continue
            nxt = str(ids[i+1])
            d = next_counts[str(m0)]
            d[nxt] = d.get(nxt, 0) + 1

    def symbolize(ids: List[int], H: list[int], P: list[int]) -> List[Tuple[int,int,int]]:
        out = []
        i = 0
        n = len(ids)
        while i < n:
            best = -1
            best_j = i + 1
            max_try = min(max_len, n - i)
            for L in range(max_try, 0, -1):
                if L == 1:
                    h = (ids[i] + 1) & MASK64
                else:
                    h = span_hash(H, P, i, i+L)
                m = idx_by_len_hash.get((L, int(h)))
                if m is not None:
                    best = m
                    best_j = i + L
                    break
            out.append((best, i, best_j))
            i = best_j
        return out

    # Loop: new metric candidates are spans that come from adjacent symbols; selection only by frequency
    for layer in range(1, max_layers + 1):
        cand_freq = Counter()               # key: (L,h) -> freq
        cand_next = defaultdict(Counter)    # key: (L,h) -> next token id -> count

        for ids in corpus_ids:
            H, P = build_prefix_hash(ids, base=hash_base)
            sym = symbolize(ids, H, P)
            for i in range(len(sym) - 1):
                ma, sa, ea = sym[i]
                mb, sb, eb = sym[i+1]
                if ma < 0 or mb < 0:
                    continue
                start = sa
                end = eb
                L = end - start
                if L < 2 or L > max_len:
                    continue
                h = span_hash(H, P, start, end)
                key = (int(L), int(h))
                if key in idx_by_len_hash:
                    continue
                cand_freq[key] += 1
                if end < len(ids):
                    cand_next[key][ids[end]] += 1

        candidates = [(k, f) for k, f in cand_freq.items() if f >= min_freq and k not in idx_by_len_hash]
        candidates.sort(key=lambda x: x[1], reverse=True)
        if max_new_metrics_per_layer and max_new_metrics_per_layer > 0:
            candidates = candidates[:max_new_metrics_per_layer]

        if not candidates:
            break

        added = 0
        for (L, h), f in candidates:
            if (L, h) in idx_by_len_hash:
                continue
            metrics.append(Metric(mid=mid, layer=layer, length=int(L), freq=int(f), h=int(h)))
            idx_by_len_hash[(int(L), int(h))] = mid
            next_counts[str(mid)] = {str(tid): int(c) for tid, c in cand_next.get((L, h), {}).items()}
            mid += 1
            added += 1

        if added == 0:
            break

    # -------------------------------------------------------------------------
    # Meta-frequency "decisions": learn how to choose a metric-length given state,
    # purely from frequency of which choice best predicts the observed next token.
    #
    # State abstraction (generic, still frequency-only):
    #   state_key = f"{last_token_id}|{mask}"
    # where mask is a bitmask over available lengths in [1..decision_max_len_for_mask].
    #
    # Decision:
    #   choose length L* that maximizes count(actual_next | suffix_metric_of_length_L).
    # (ties resolved by larger L, then by larger total next_counts mass)
    # -------------------------------------------------------------------------
    decision_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def available_suffix_metrics(ids: List[int], pos: int, H: list[int], P: list[int]) -> Dict[int, int]:
        """
        For a given position pos (context is ids[:pos+1], last token at pos),
        return {length -> mid} for suffix metrics matching ids[pos-L+1 : pos+1].
        """
        out: Dict[int, int] = {}
        max_ctx = min(max_len, pos + 1)
        for L in range(1, max_ctx + 1):
            if L == 1:
                h = (ids[pos] + 1) & MASK64
            else:
                l = pos + 1 - L
                r = pos + 1
                h = span_hash(H, P, l, r)
            mid_ = idx_by_len_hash.get((L, int(h)))
            if mid_ is not None:
                out[L] = mid_
        return out

    def length_mask(lengths: List[int]) -> int:
        m = 0
        for L in lengths:
            if 1 <= L <= decision_max_len_for_mask:
                m |= (1 << (L - 1))
        return m

    # Learn decisions from the corpus directly
    for ids in corpus_ids:
        if len(ids) < 2:
            continue
        H, P = build_prefix_hash(ids, base=hash_base)
        for pos in range(0, len(ids) - 1):
            last_tid = ids[pos]
            actual_next = ids[pos + 1]

            avail = available_suffix_metrics(ids, pos, H, P)
            if not avail:
                continue

            mask = length_mask(list(avail.keys()))
            state_key = f"{last_tid}|{mask}"

            # Choose length by best support for actual_next (frequency only)
            best_L = None
            best_support = -1
            best_mass = -1
            for L, mid_ in avail.items():
                nc = next_counts.get(str(mid_))
                if not nc:
                    continue
                support = int(nc.get(str(actual_next), 0))
                mass = sum(int(v) for v in nc.values())
                if support > best_support or (support == best_support and (best_L is None or L > best_L)) or (support == best_support and L == best_L and mass > best_mass):
                    best_support = support
                    best_L = L
                    best_mass = mass

            if best_L is None:
                continue

            decision_counts[state_key][str(best_L)] += 1

    # Convert defaultdicts to plain dict
    decision_counts = {k: dict(v) for k, v in decision_counts.items()}

    config = {
        "created_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "corpus_path": corpus_path,
        "min_freq": min_freq,
        "max_layers": max_layers,
        "max_len": max_len,
        "max_new_metrics_per_layer": max_new_metrics_per_layer,
        "max_docs": max_docs,
        "docs_used": len(corpus_ids),
        "total_tokens": total_tokens,
        "num_metrics": len(metrics),
        "hash_base": int(hash_base),
        "hash_mod": "2^64",
        "decision_state": "last_token_id + length_mask",
        "decision_max_len_for_mask": int(decision_max_len_for_mask),
        "decision_num_states": int(len(decision_counts)),
    }

    save_artifacts(
        out_dir,
        config=config,
        metrics=metrics,
        next_counts=next_counts,
        unigram_counts=unigram_counts,
        decision_counts=decision_counts,
    )
    return config
