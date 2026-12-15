"""Ranking metrics for top-k recommendation with binary relevance."""

import math
from typing import Sequence, Set


def precision_at_k(recommended: Sequence[str], relevant: Set[str], k: int) -> float:
    """Fraction of the top-k recommendations that are relevant."""
    if k <= 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


def recall_at_k(recommended: Sequence[str], relevant: Set[str], k: int) -> float:
    """Fraction of the relevant items that appear in the top-k."""
    if not relevant:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[str], relevant: Set[str], k: int) -> float:
    """Normalised discounted cumulative gain: rewards hits near the top."""
    dcg = sum(1.0 / math.log2(rank + 2) for rank, item in enumerate(recommended[:k]) if item in relevant)
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def hit_at_k(recommended: Sequence[str], relevant: Set[str], k: int) -> float:
    """1.0 if at least one relevant item is in the top-k, else 0.0."""
    return 1.0 if any(item in relevant for item in recommended[:k]) else 0.0
