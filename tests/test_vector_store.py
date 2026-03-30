"""
Tests for VectorStore and related types.

Run with:  pytest tests/test_vector_store.py -v
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from synapse.vector_store import MemoryEntry, SearchResult, VectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def unit(v: list[float]) -> list[float]:
    """Return a unit-length version of v."""
    arr = np.array(v, dtype=np.float64)
    return (arr / np.linalg.norm(arr)).tolist()


def make_store(*qa_pairs: tuple[str, str, list[float]]) -> VectorStore:
    store = VectorStore()
    for q, a, emb in qa_pairs:
        store.add(q, a, unit(emb))
    return store


# ---------------------------------------------------------------------------
# MemoryEntry
# ---------------------------------------------------------------------------

class TestMemoryEntry:
    def test_is_frozen(self):
        entry = MemoryEntry(question="Q", answer="A", embedding=(1.0,))
        with pytest.raises((AttributeError, TypeError)):
            entry.question = "other"  # type: ignore[misc]

    def test_auto_id(self):
        e1 = MemoryEntry(question="Q", answer="A", embedding=(1.0,))
        e2 = MemoryEntry(question="Q", answer="A", embedding=(1.0,))
        assert e1.id != e2.id

    def test_explicit_id(self):
        entry = MemoryEntry(question="Q", answer="A", embedding=(1.0,), id="fixed")
        assert entry.id == "fixed"

    def test_embedding_is_tuple(self):
        entry = MemoryEntry(question="Q", answer="A", embedding=(0.5, 0.5))
        assert isinstance(entry.embedding, tuple)


# ---------------------------------------------------------------------------
# VectorStore — add / delete / len
# ---------------------------------------------------------------------------

class TestVectorStoreBasic:
    def test_empty_len(self):
        assert len(VectorStore()) == 0

    def test_add_returns_id(self):
        store = VectorStore()
        eid = store.add("Q", "A", unit([1.0, 0.0]))
        assert isinstance(eid, str) and len(eid) > 0

    def test_len_after_add(self):
        store = VectorStore()
        store.add("Q1", "A1", unit([1.0, 0.0]))
        store.add("Q2", "A2", unit([0.0, 1.0]))
        assert len(store) == 2

    def test_delete_existing(self):
        store = VectorStore()
        eid = store.add("Q", "A", unit([1.0, 0.0]))
        assert store.delete(eid) is True
        assert len(store) == 0

    def test_delete_nonexistent(self):
        store = VectorStore()
        assert store.delete("no-such-id") is False

    def test_delete_correct_entry(self):
        store = VectorStore()
        id1 = store.add("Q1", "A1", unit([1.0, 0.0]))
        store.add("Q2", "A2", unit([0.0, 1.0]))
        store.delete(id1)
        assert len(store) == 1

    def test_add_rejects_empty_embedding(self):
        with pytest.raises(ValueError, match="non-empty"):
            VectorStore().add("Q", "A", [])

    def test_embedding_coerced_to_float(self):
        store = VectorStore()
        store.add("Q", "A", [1, 0])       # int list
        results = store.search([1.0, 0.0], topk=1, threshold=0.0)
        assert len(results) == 1


# ---------------------------------------------------------------------------
# VectorStore — search / lookup
# ---------------------------------------------------------------------------

class TestVectorStoreSearch:
    def test_exact_match_returns_score_1(self):
        v = unit([1.0, 2.0, 3.0])
        store = make_store(("Q", "A", v))
        results = store.search(v, topk=1, threshold=0.0)
        assert len(results) == 1
        assert math.isclose(results[0].score, 1.0, abs_tol=1e-5)

    def test_orthogonal_vectors_score_zero(self):
        store = make_store(("Q", "A", [1.0, 0.0]))
        results = store.search([0.0, 1.0], topk=1, threshold=0.0)
        assert len(results) == 1
        assert math.isclose(results[0].score, 0.0, abs_tol=1e-5)

    def test_threshold_filters_low_scores(self):
        store = make_store(("Q", "A", [1.0, 0.0]))
        results = store.search([0.0, 1.0], topk=5, threshold=0.5)
        assert results == []

    def test_topk_limits_results(self):
        store = make_store(
            ("Q1", "A1", [1.0, 0.1]),
            ("Q2", "A2", [1.0, 0.2]),
            ("Q3", "A3", [1.0, 0.3]),
        )
        results = store.search([1.0, 0.0], topk=2, threshold=0.0)
        assert len(results) == 2

    def test_results_ordered_by_score_descending(self):
        store = make_store(
            ("close", "A",   [1.0, 0.01]),
            ("far",   "A",   [0.0, 1.0]),
            ("mid",   "A",   [1.0, 0.5]),
        )
        results = store.search([1.0, 0.0], topk=3, threshold=0.0)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_store_returns_empty(self):
        assert VectorStore().search([1.0, 0.0], topk=5, threshold=0.0) == []

    def test_topk_zero_returns_empty(self):
        store = make_store(("Q", "A", [1.0, 0.0]))
        assert store.search([1.0, 0.0], topk=0, threshold=0.0) == []

    def test_lookup_uses_lower_default_threshold(self):
        # orthogonal vector scores ~0; lookup default (0.5) should exclude it
        store = make_store(("Q", "A", [1.0, 0.0]))
        assert store.lookup([0.0, 1.0], topk=5, threshold=0.5) == []

    def test_search_and_lookup_call_same_core(self):
        """search and lookup on the same args must return identical results."""
        v = unit([1.0, 2.0])
        store = make_store(("Q", "A", v))
        q = unit([1.0, 1.9])
        s = store.search(q, topk=3, threshold=0.8)
        l = store.lookup(q, topk=3, threshold=0.8)
        assert [(r.entry.id, r.score) for r in s] == [(r.entry.id, r.score) for r in l]

    def test_zero_query_raises(self):
        store = make_store(("Q", "A", [1.0, 0.0]))
        with pytest.raises(ValueError, match="zero magnitude"):
            store.search([0.0, 0.0], topk=1, threshold=0.0)

    def test_zero_stored_embedding_raises_on_matrix_build(self):
        store = VectorStore()
        # Bypass validation to sneak in a zero vector (as if loaded from corrupt file)
        from synapse.vector_store import MemoryEntry
        bad = MemoryEntry(question="Q", answer="A", embedding=(0.0, 0.0), id="bad")
        store._entries["bad"] = bad
        with pytest.raises(ValueError, match="Zero-magnitude"):
            store.search([1.0, 0.0], topk=1, threshold=0.0)

    def test_matrix_rebuilt_after_delete(self):
        store = make_store(("Q1", "A1", [1.0, 0.0]), ("Q2", "A2", [0.0, 1.0]))
        ids = list(store._entries.keys())
        store.delete(ids[0])
        results = store.search([1.0, 0.0], topk=5, threshold=0.0)
        assert len(results) == 1
        assert results[0].entry.question == "Q2"

    def test_result_type(self):
        store = make_store(("Q", "A", [1.0, 0.0]))
        results = store.search([1.0, 0.0], topk=1, threshold=0.0)
        assert isinstance(results[0], SearchResult)
        assert isinstance(results[0].entry, MemoryEntry)
        assert isinstance(results[0].score, float)


# ---------------------------------------------------------------------------
# VectorStore — persistence
# ---------------------------------------------------------------------------

class TestVectorStorePersistence:
    def test_round_trip(self, tmp_path: Path):
        path = str(tmp_path / "store.json")
        store = VectorStore(persist_path=path)
        store.add("Q1", "A1", unit([1.0, 0.0]))
        store.add("Q2", "A2", unit([0.0, 1.0]))

        store2 = VectorStore(persist_path=path)
        assert len(store2) == 2

    def test_entries_survive_delete(self, tmp_path: Path):
        path = str(tmp_path / "store.json")
        store = VectorStore(persist_path=path)
        id1 = store.add("Q1", "A1", unit([1.0, 0.0]))
        store.add("Q2", "A2", unit([0.0, 1.0]))
        store.delete(id1)

        store2 = VectorStore(persist_path=path)
        assert len(store2) == 1
        assert list(store2._entries.values())[0].question == "Q2"

    def test_corrupt_file_raises_value_error(self, tmp_path: Path):
        path = tmp_path / "store.json"
        path.write_text("not json at all", encoding="utf-8")
        with pytest.raises(ValueError, match="Failed to load"):
            VectorStore(persist_path=str(path))

    def test_atomic_write_uses_tmp(self, tmp_path: Path):
        """After add(), a .tmp file must NOT linger (it was renamed away)."""
        path = tmp_path / "store.json"
        store = VectorStore(persist_path=str(path))
        store.add("Q", "A", unit([1.0, 0.0]))
        assert path.exists()
        assert not path.with_suffix(".tmp").exists()

    def test_file_is_valid_json(self, tmp_path: Path):
        path = str(tmp_path / "store.json")
        store = VectorStore(persist_path=path)
        store.add("Q", "A", unit([1.0, 2.0]))
        data = json.loads(Path(path).read_text())
        assert isinstance(data, list)
        assert data[0]["question"] == "Q"
