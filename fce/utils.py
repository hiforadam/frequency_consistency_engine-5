import json, gzip, os
from typing import Any, Dict

def save_json(path: str, obj: Any, compress: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if compress or path.endswith(".gz"):
        if not path.endswith(".gz"):
            path = path + ".gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

def load_json(path: str) -> Any:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def safe_log(x: float, eps: float = 1e-12) -> float:
    import math
    return math.log(max(x, eps))
