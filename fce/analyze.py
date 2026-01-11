from __future__ import annotations
from typing import Dict, List
import os
from .model_io import load_artifacts
from .tokenize import Vocab

def summarize(artifacts_root: str, top: int = 40, show_unigrams: bool = True, show_decisions: bool = True) -> str:
    model_dir = os.path.join(artifacts_root, "model") if os.path.isdir(os.path.join(artifacts_root, "model")) else artifacts_root
    tokenizer_dir = os.path.join(artifacts_root, "tokenizer") if os.path.isdir(os.path.join(artifacts_root, "tokenizer")) else os.path.join(os.path.dirname(model_dir), "tokenizer")

    vocab = Vocab.load(tokenizer_dir)
    config, metrics, next_counts, unigram_counts, decision_counts = load_artifacts(model_dir)

    by_layer: Dict[int, List] = {}
    for m in metrics:
        by_layer.setdefault(m.layer, []).append(m)
    for k in by_layer:
        by_layer[k].sort(key=lambda x: x.freq, reverse=True)

    lines = []
    lines.append("CONFIG:")
    for k in sorted(config.keys()):
        lines.append(f"  {k}: {config[k]}")
    lines.append("")

    if show_unigrams and unigram_counts:
        lines.append("TOP UNIGRAMS (decoded via tokenizer only):")
        items = sorted(unigram_counts.items(), key=lambda x: x[1], reverse=True)[:top]
        for tid_s, f in items:
            tid = int(tid_s)
            tok = vocab.id_to_token.get(tid, "<UNK>")
            lines.append(f"  id={tid:<6} freq={int(f):<7} token={tok!r}")
        lines.append("")

    for layer in sorted(by_layer.keys()):
        lines.append(f"TOP METRICS - LAYER {layer}:")
        for m in by_layer[layer][:top]:
            lines.append(f"  mid={m.mid:<7} freq={m.freq:<7} len={m.length:<3} hash={m.h}")
        lines.append("")

    if show_decisions:
        lines.append("META-FREQUENCY DECISIONS (choose length | state):")
        lines.append(f"  num_states: {len(decision_counts)}")
        # show states with most observations
        scored = []
        for state, counts in decision_counts.items():
            total = sum(int(v) for v in counts.values())
            scored.append((total, state, counts))
        scored.sort(reverse=True, key=lambda x: x[0])
        for total, state, counts in scored[:top]:
            # show a compact top-choices list
            top_choices = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:6]
            lines.append(f"  state={state} total={total} choices={top_choices}")
        lines.append("")

    return "\n".join(lines)
