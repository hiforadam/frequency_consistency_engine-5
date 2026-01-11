# Frequency Consistency Engine (FCE) — Frequency-only + Meta-frequency decisions

This version matches your final objective:

1) **Seed metric (only explicit metric):** `freq(token_id)` over the corpus.
2) **Frequency loop:** discover new *metrics/patterns* and compute **their frequency**.
3) **Meta-frequency decisions:** learn decision frequencies for how to *use* those patterns,
   still using **frequency only** (no extra heuristics/metrics).

## Key separation (LLM-like)
- **Tokenizer** stores token strings: `artifacts/tokenizer/vocab.json`
- **Model** stores *no token strings* and *no token sequences*:
  - `metrics.json.gz` : (length, 64-bit hash, freq, layer)
  - `next_counts.json.gz` : next-token-id frequency tables
  - `unigram_counts.json.gz` : token-id frequencies
  - `decision_counts.json.gz` : **meta-frequency** decision tables

## Meta-frequency decision concept
Instead of a fixed rule like “always take the longest suffix”, the build step learns:

> Which **pattern-length choice** tended to best support the *observed next token*,
> conditioned on a state derived from the available pattern lengths.

State is intentionally generic:
- `state_key = f"{last_token_id}|{mask}"`
- `mask` is a bitmask over which suffix-lengths are available.

The decision table stores counts:
- `decision_counts[state_key][length] += 1`

Generation samples a length from these counts (optionally with `--decision_temperature`),
then samples the next token from the corresponding next-token frequency table.

## Build
```bash
python main.py build --corpus /path/to/corpus.jsonl --out artifacts \
  --min_freq 3 --max_layers 6 --max_len 32 --max_new_metrics_per_layer 20000 \
  --decision_max_len_for_mask 32
```

## Generate
```bash
python main.py generate --artifacts artifacts --prompt "By this time I realised that she" \
  --max_new_tokens 120 --temperature 0.9 --top_k 80 --seed 42 \
  --repeat_window 48 --repeat_penalty 1.6 --trigram_penalty 2.8 \
  --decision_temperature 1.0
```

## Analyze
```bash
python main.py analyze --artifacts artifacts --top 40
```
