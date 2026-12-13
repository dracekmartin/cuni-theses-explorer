"""The exact search that every index is measured against, how it reads vectors, ranks theses."""

from __future__ import annotations

import struct

import common
import exact_search
import numpy as np
import pytest
from common import _HalfvecLoader, rank_theses
from exact_search import find_nearest


def test_nearest_rows_across_blocks_rank_ties_by_the_lower_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Rows 8 to 11 point as rows 0 to 3 do, so their cosines tie exactly, in other blocks.
    vectors = np.vstack([np.eye(8), 2 * np.eye(8)[:4]]).astype(np.float16)
    queries = np.array([[8, 7, 6, 5, 4, 3, 2, 1]], dtype=np.float32)
    monkeypatch.setattr(exact_search, "BLOCK", 5)
    rows, scores = find_nearest(queries, vectors, 6)
    assert rows[0].tolist() == [0, 8, 1, 9, 2, 10]
    norm = float(np.linalg.norm(queries[0]))
    np.testing.assert_allclose(
        scores[0], [8 / norm, 8 / norm, 7 / norm, 7 / norm, 6 / norm, 6 / norm]
    )


def test_nearest_rows_match_a_sort_of_all_cosines(monkeypatch: pytest.MonkeyPatch) -> None:
    generator = np.random.default_rng(8)
    vectors = generator.standard_normal((50, 16)).astype(np.float16)
    queries = generator.standard_normal((3, 16)).astype(np.float32)
    monkeypatch.setattr(exact_search, "BLOCK", 7)
    rows, _ = find_nearest(queries, vectors, 10)
    full = vectors.astype(np.float32)
    full /= np.linalg.norm(full, axis=1, keepdims=True)
    cosines = queries @ full.T / np.linalg.norm(queries, axis=1, keepdims=True)
    for number in range(len(queries)):
        assert rows[number].tolist() == np.argsort(-cosines[number])[:10].tolist()


def test_theses_rank_by_their_best_chunk_and_ties_by_the_lower_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(common, "RUN_THESES", 2)
    chunks = [("b", 0.9), ("a", 0.9), ("b", 0.8), ("c", 0.7)]
    assert rank_theses(chunks) == [("a", 0.9), ("b", 0.9)]


def test_halfvec_loader_reads_the_binary_form_of_pgvector() -> None:
    data = struct.pack(">hh", 3, 0) + np.array([1.5, -0.25, 3.0], dtype=">f2").tobytes()
    loaded = _HalfvecLoader(0).load(data)
    assert loaded.dtype == np.float16
    assert loaded.tolist() == [1.5, -0.25, 3.0]
