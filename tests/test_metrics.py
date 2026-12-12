import numpy as np
import pytest

from placelens_vpr.metrics import positive_indices, recall_at_k


@pytest.mark.parametrize(("query", "expected"), [
    (42, {40, 41, 42, 43, 44}),
    (0, {0, 1, 2}),
    (199, {197, 198, 199}),
])
def test_positive_indices_and_boundaries(query, expected):
    assert positive_indices(query) == expected


def test_tolerance_configuration():
    assert positive_indices(2, reference_count=5, tolerance=0) == {2}
    assert positive_indices(2, reference_count=5, tolerance=10) == set(range(5))


@pytest.mark.parametrize("kwargs", [
    {"query_index": -1}, {"query_index": 200},
    {"query_index": 0, "reference_count": 0},
    {"query_index": 0, "tolerance": -1},
])
def test_invalid_ground_truth_values(kwargs):
    with pytest.raises(ValueError):
        positive_indices(**kwargs)


@pytest.mark.parametrize("query", [True, 1.5])
def test_non_integer_query(query):
    with pytest.raises(TypeError):
        positive_indices(query)


def test_known_recall_and_original_query_ids():
    # Query 42 hits at rank 1; query 100 hits at rank 2; query 199 misses.
    rankings = [[40, 90, 100], [0, 102, 90], [0, 1, 2]]
    queries = [42, 100, 199]
    assert recall_at_k(rankings, queries, 1) == pytest.approx(1 / 3)
    assert recall_at_k(rankings, queries, 2) == pytest.approx(2 / 3)
    assert recall_at_k(rankings, queries, 3) == pytest.approx(2 / 3)


def test_multiple_positives_count_once():
    assert recall_at_k([[40, 41, 42], [0, 1, 2]], [42, 100], 3) == 0.5


def test_numpy_rankings_for_all_reported_k():
    queries = np.array([0, 199])
    rankings = np.array([range(10), range(199, 189, -1)])
    for k in (1, 5, 10):
        assert recall_at_k(rankings, queries, np.int64(k)) == 1.0


@pytest.mark.parametrize(("rankings", "queries", "k"), [
    ([], [], 1), ([[0]], [0, 1], 1), ([[0]], [0], 0),
    ([[0]], [0], 2), ([[200]], [0], 1), ([[-1]], [0], 1),
    ([[0, 0]], [0], 1), ([[0], [1]], [0, 0], 1),
])
def test_invalid_evaluation(rankings, queries, k):
    with pytest.raises(ValueError):
        recall_at_k(rankings, queries, k)


def test_non_integer_reference():
    with pytest.raises(TypeError):
        recall_at_k([[0.0]], [0], 1)
