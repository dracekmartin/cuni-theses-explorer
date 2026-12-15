"""The exact search that every index is measured against, how it reads vectors, ranks theses."""

from __future__ import annotations

import struct

import common
import numpy as np
import pytest
from common import ThesisNumbers, _HalfvecLoader, rank_theses
from exact_search import find_nearest
from numpy.typing import NDArray


def split(vectors: NDArray[np.float16], size: int) -> list[NDArray[np.float16]]:
    return [vectors[start : start + size] for start in range(0, len(vectors), size)]


def test_nearest_rows_across_blocks_rank_ties_by_the_lower_row() -> None:
    # Rows 8 to 11 point as rows 0 to 3 do, so their cosines tie exactly, in other blocks.
    vectors = np.vstack([np.eye(8), 2 * np.eye(8)[:4]]).astype(np.float16)
    queries = np.array([[8, 7, 6, 5, 4, 3, 2, 1]], dtype=np.float32)
    rows, scores = find_nearest(queries, split(vectors, 5), 6)
    assert rows[0].tolist() == [0, 8, 1, 9, 2, 10]
    norm = float(np.linalg.norm(queries[0]))
    np.testing.assert_allclose(
        scores[0], [8 / norm, 8 / norm, 7 / norm, 7 / norm, 6 / norm, 6 / norm]
    )


def test_nearest_rows_match_a_sort_of_all_cosines() -> None:
    generator = np.random.default_rng(8)
    vectors = generator.standard_normal((50, 16)).astype(np.float16)
    queries = generator.standard_normal((3, 16)).astype(np.float32)
    rows, _ = find_nearest(queries, split(vectors, 7), 10)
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


def test_a_thesis_keeps_the_number_of_its_first_row() -> None:
    numbers = ThesisNumbers()
    assert [numbers.number(thesis) for thesis in ["b", "a", "b", "c", "a"]] == [0, 1, 0, 2, 1]
    assert numbers.theses == ["b", "a", "c"]


def test_halfvec_loader_reads_the_binary_form_of_pgvector() -> None:
    data = struct.pack(">hh", 3, 0) + np.array([1.5, -0.25, 3.0], dtype=">f2").tobytes()
    loaded = _HalfvecLoader(0).load(data)
    assert loaded.dtype == np.float16
    assert loaded.tolist() == [1.5, -0.25, 3.0]
