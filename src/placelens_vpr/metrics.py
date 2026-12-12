"""Ground truth and Recall@K for aligned, numerically indexed sequences."""

from collections.abc import Sequence
from numbers import Integral


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def positive_indices(
    query_index: int, reference_count: int = 200, tolerance: int = 2
) -> set[int]:
    """Return reference indices within tolerance of an aligned query index.

    Indices are zero-based and bounded by the reference sequence. This index
    convention assumes aligned sequences; it is not a physical distance rule.
    """
    query_index = _integer(query_index, "query_index")
    reference_count = _integer(reference_count, "reference_count")
    tolerance = _integer(tolerance, "tolerance")
    if reference_count <= 0:
        raise ValueError("reference_count must be positive")
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    if not 0 <= query_index < reference_count:
        raise ValueError("query_index must be within the aligned reference sequence")
    start = max(0, query_index - tolerance)
    stop = min(reference_count, query_index + tolerance + 1)
    return set(range(start, stop))


def recall_at_k(
    ranked_indices: Sequence[Sequence[int]],
    query_indices: Sequence[int],
    k: int,
    *,
    reference_count: int = 200,
    tolerance: int = 2,
) -> float:
    """Return the fraction of queries with a positive in the first K results.

    Each ranking row corresponds to the query ID at the same position in
    query_indices and lists unique reference IDs from best to worst. Original
    query IDs must be retained when evaluating a subset. Rows must contain at
    least K entries. Empty evaluations and malformed rankings are rejected.
    """
    k = _integer(k, "k")
    if k <= 0:
        raise ValueError("k must be positive")
    if len(query_indices) == 0:
        raise ValueError("At least one query is required")
    if len(ranked_indices) != len(query_indices):
        raise ValueError("Provide one ranking row per query")

    hits = 0
    seen_queries: set[int] = set()
    for query_index, ranking in zip(query_indices, ranked_indices):
        positives = positive_indices(query_index, reference_count, tolerance)
        if query_index in seen_queries:
            raise ValueError("query_indices must be unique")
        seen_queries.add(query_index)
        if len(ranking) < k:
            raise ValueError("Each ranking must contain at least k references")
        references = [_integer(index, "reference index") for index in ranking]
        if any(not 0 <= index < reference_count for index in references):
            raise ValueError("Reference indices must be within the reference sequence")
        if len(set(references)) != len(references):
            raise ValueError("Each ranking must contain unique reference indices")
        hits += bool(positives.intersection(references[:k]))
    return hits / len(query_indices)
