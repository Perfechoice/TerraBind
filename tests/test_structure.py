from __future__ import annotations

import numpy as np

from terrabind_chembert.structure import best_subsequence_match, distance_to_bins


def test_best_subsequence_match_finds_exact_segment() -> None:
    match = best_subsequence_match("PQITLWQRP", "AAAAAPQITLWQRPBBBB")
    assert match is not None
    assert match.identity == 1.0
    assert match.chain_start == 5
    assert match.chain_end == 14
    assert match.aligned_length == 9
    assert match.target_start == 0
    assert match.target_end == 9


def test_best_subsequence_match_handles_partial_overlap() -> None:
    match = best_subsequence_match("ABCDE", "XXABXDEYY")
    assert match is not None
    assert match.target_start == 0
    assert match.target_end == 5
    assert match.chain_start == 2
    assert match.chain_end == 7
    assert match.aligned_length == 5
    assert match.matches == 4
    assert 0.79 < match.identity < 0.81


def test_best_subsequence_match_finds_internal_domain() -> None:
    match = best_subsequence_match("MNNPQITLWQRPLVTIKIGGQLKZZ", "PQITLWQRPLVTIKIGGQLK")
    assert match is not None
    assert match.identity == 1.0
    assert match.target_start == 3
    assert match.target_end == 23
    assert match.chain_start == 0
    assert match.chain_end == 20


def test_distance_to_bins() -> None:
    distances = np.array([[2.0, 5.0, 21.9]], dtype=np.float32)
    edges = np.array([2.0, 4.0, 8.0, 22.0], dtype=np.float32)
    bins = distance_to_bins(distances, edges)
    assert bins.tolist() == [[0, 1, 2]]
