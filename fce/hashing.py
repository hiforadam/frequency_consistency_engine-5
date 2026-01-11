from __future__ import annotations
from typing import List, Tuple

MASK64 = (1 << 64) - 1

def _mul64(a: int, b: int) -> int:
    return (a * b) & MASK64

def _add64(a: int, b: int) -> int:
    return (a + b) & MASK64

def build_prefix_hash(ids: List[int], base: int) -> tuple[list[int], list[int]]:
    """
    64-bit polynomial rolling hash (mod 2^64).
    H[i+1] = H[i]*base + (ids[i]+1)
    """
    n = len(ids)
    H = [0] * (n + 1)
    P = [1] * (n + 1)
    for i, x in enumerate(ids):
        H[i+1] = _add64(_mul64(H[i], base), (int(x) + 1) & MASK64)
        P[i+1] = _mul64(P[i], base)
    return H, P

def span_hash(H: list[int], P: list[int], l: int, r: int) -> int:
    return (H[r] - (H[l] * P[r-l] & MASK64)) & MASK64
