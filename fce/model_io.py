from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple
import os, json, gzip

@dataclass
class Metric:
    mid: int
    layer: int
    length: int
    freq: int
    h: int  # 64-bit hash

def _save_json_gz(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)

def _load_json_gz(path: str) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)

def save_artifacts(
    out_dir: str,
    config: Dict[str, Any],
    metrics: List[Metric],
    next_counts: Dict[str, Dict[str, int]],
    unigram_counts: Dict[str, int],
    decision_counts: Dict[str, Dict[str, int]],
) -> None:
    """
    Model artifacts store:
      - metrics (numeric hashes only)
      - next-token tables (token IDs only)
      - unigram freq (token IDs only)
      - decision tables (meta-frequency): P(choose_length | state) as counts
    Token *strings* live only in tokenizer vocab.
    """
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)

    _save_json_gz(os.path.join(out_dir, "metrics.json.gz"), [asdict(m) for m in metrics])
    _save_json_gz(os.path.join(out_dir, "next_counts.json.gz"), next_counts)
    _save_json_gz(os.path.join(out_dir, "unigram_counts.json.gz"), unigram_counts)
    _save_json_gz(os.path.join(out_dir, "decision_counts.json.gz"), decision_counts)

def load_artifacts(artifacts_dir: str) -> tuple[Dict[str, Any], List[Metric], Dict[str, Dict[str, int]], Dict[str, int], Dict[str, Dict[str, int]]]:
    with open(os.path.join(artifacts_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    raw = _load_json_gz(os.path.join(artifacts_dir, "metrics.json.gz"))
    metrics = [Metric(**r) for r in raw]
    next_counts = _load_json_gz(os.path.join(artifacts_dir, "next_counts.json.gz"))
    unigram_counts = _load_json_gz(os.path.join(artifacts_dir, "unigram_counts.json.gz"))
    # decision counts may not exist in older artifacts
    dec_path = os.path.join(artifacts_dir, "decision_counts.json.gz")
    decision_counts = _load_json_gz(dec_path) if os.path.exists(dec_path) else {}
    return config, metrics, next_counts, unigram_counts, decision_counts

def build_hash_index(metrics: List[Metric]) -> dict[tuple[int,int], int]:
    idx = {}
    for m in metrics:
        idx[(m.length, m.h)] = m.mid
    return idx
