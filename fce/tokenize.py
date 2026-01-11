import re
import json
import os
from typing import List, Dict

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\sA-Za-z\d]", re.UNICODE)

class Vocab:
    """
    Token strings live here (tokenizer).
    The model uses ONLY token IDs (ints) and numeric hashes.
    """
    def __init__(self, token_to_id: Dict[str, int] | None = None):
        self.token_to_id = token_to_id or {}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

    @staticmethod
    def build(token_lists: List[List[str]], min_freq: int = 1) -> "Vocab":
        from collections import Counter
        c = Counter()
        for toks in token_lists:
            c.update(toks)
        items = [("<UNK>", 0)]
        for tok, f in sorted(c.items(), key=lambda x: (-x[1], x[0])):
            if f >= min_freq and tok != "<UNK>":
                items.append((tok, len(items)))
        return Vocab({t: i for t, i in items})

    def encode(self, tokens: List[str]) -> List[int]:
        unk = self.token_to_id.get("<UNK>", 0)
        return [self.token_to_id.get(t, unk) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.id_to_token.get(int(i), "<UNK>") for i in ids]

    def save(self, dir_path: str) -> None:
        os.makedirs(dir_path, exist_ok=True)
        with open(os.path.join(dir_path, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(self.token_to_id, f, ensure_ascii=False)

    @staticmethod
    def load(dir_path: str) -> "Vocab":
        with open(os.path.join(dir_path, "vocab.json"), "r", encoding="utf-8") as f:
            token_to_id = json.load(f)
        return Vocab(token_to_id)

def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return _TOKEN_RE.findall(text)

def detokenize(tokens: List[str]) -> str:
    out = []
    for t in tokens:
        if not out:
            out.append(t)
            continue
        if t in [".", ",", "!", "?", ":", ";", ")", "]", "}", "%"]:
            out.append(t)
        elif out[-1] in ["(", "[", "{", "$", "#"]:
            out.append(t)
        else:
            out.append(" " + t)
    return "".join(out)

def detokenize_ids(vocab: Vocab, ids: List[int]) -> str:
    return detokenize(vocab.decode(ids))
