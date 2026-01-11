#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, sys, json
from fce.build import build_frequency_loop
from fce.generate import generate
from fce.analyze import summarize

def main():
    p = argparse.ArgumentParser(description="FCE: frequency-only loop + meta-frequency decisions (tokens live only in tokenizer)")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build artifacts: seed=freq(token_id), then freq loop over discovered metrics, then learn decision frequencies")
    b.add_argument("--corpus", required=True, help="Path to JSONL corpus with {'text': ...}")
    b.add_argument("--out", default="artifacts", help="Output artifacts root directory")
    b.add_argument("--min_freq", type=int, default=3)
    b.add_argument("--max_layers", type=int, default=6)
    b.add_argument("--max_len", type=int, default=32)
    b.add_argument("--max_new_metrics_per_layer", type=int, default=20000)
    b.add_argument("--max_docs", type=int, default=None)
    b.add_argument("--decision_max_len_for_mask", type=int, default=32, help="Mask lengths up to this value in decision state")

    g = sub.add_parser("generate", help="Generate token-by-token using only frequency tables and learned decision frequencies")
    g.add_argument("--artifacts", required=True, help="Artifacts root directory")
    g.add_argument("--prompt", required=True)
    g.add_argument("--max_new_tokens", type=int, default=120)
    g.add_argument("--temperature", type=float, default=0.9)
    g.add_argument("--top_k", type=int, default=80)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--repeat_window", type=int, default=48)
    g.add_argument("--repeat_penalty", type=float, default=1.6)
    g.add_argument("--trigram_penalty", type=float, default=2.8)
    g.add_argument("--decision_temperature", type=float, default=1.0, help="Sampling temperature for length-choice decisions")

    a = sub.add_parser("analyze", help="Summarize artifacts (metrics are numeric hashes, plus meta-frequency decision table)")
    a.add_argument("--artifacts", required=True)
    a.add_argument("--top", type=int, default=40)
    a.add_argument("--no_unigrams", action="store_true")
    a.add_argument("--no_decisions", action="store_true")

    args = p.parse_args()

    if args.cmd == "build":
        if not os.path.exists(args.corpus):
            print(f"ERROR: corpus not found: {args.corpus}", file=sys.stderr)
            sys.exit(1)
        tok_dir = os.path.join(args.out, "tokenizer")
        model_dir = os.path.join(args.out, "model")
        cfg = build_frequency_loop(
            corpus_path=args.corpus,
            out_dir=model_dir,
            tokenizer_dir=tok_dir,
            min_freq=args.min_freq,
            max_layers=args.max_layers,
            max_len=args.max_len,
            max_new_metrics_per_layer=args.max_new_metrics_per_layer,
            max_docs=args.max_docs,
            decision_max_len_for_mask=args.decision_max_len_for_mask,
        )
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
        return

    if args.cmd == "generate":
        print(generate(
            artifacts_root=args.artifacts,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
            repeat_window=args.repeat_window,
            repeat_penalty=args.repeat_penalty,
            trigram_penalty=args.trigram_penalty,
            decision_temperature=args.decision_temperature,
        ))
        return

    if args.cmd == "analyze":
        print(summarize(
            args.artifacts,
            top=args.top,
            show_unigrams=(not args.no_unigrams),
            show_decisions=(not args.no_decisions),
        ))
        return

if __name__ == "__main__":
    main()
