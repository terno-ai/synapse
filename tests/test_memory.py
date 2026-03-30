"""
Tests for MemorySystem.

The LLM and embed functions are replaced with deterministic stubs so tests
run without any network calls or API keys.

Run with:  pytest tests/test_memory.py -v
"""

import json
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from synapse.memory import MemorySystem
from synapse.vector_store import VectorStore


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

def _unit(v: list[float]) -> list[float]:
    arr = np.array(v, dtype=np.float64)
    return (arr / np.linalg.norm(arr)).tolist()


# Deterministic embedder: maps a string to a fixed 3-D unit vector via a
# small lookup table; falls back to a fixed vector for unknown strings.
_EMBED_TABLE: dict[str, list[float]] = {
    "What is the user's name?":      _unit([1.0, 0.1, 0.0]),
    "What is Alice called?":         _unit([0.95, 0.2, 0.0]),  # very similar to above
    "What language does the user prefer?": _unit([0.0, 1.0, 0.1]),
    "What coding language?":         _unit([0.0, 0.95, 0.2]),  # similar to above
    "Unrelated topic":               _unit([0.0, 0.0, 1.0]),
}

def stub_embed(text: str) -> list[float]:
    return _EMBED_TABLE.get(text, _unit([0.5, 0.5, 0.1]))


def make_llm_mock(consolidated: list[dict]) -> Any:
    """Return an anthropic.Anthropic mock whose messages.create returns consolidated."""
    mock_client = MagicMock()
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = json.dumps(consolidated)
    mock_response = MagicMock()
    mock_response.content = [text_block]
    mock_client.messages.create.return_value = mock_response
    return mock_client


def make_memory(llm=None, threshold=0.7, dedup_threshold=0.4) -> MemorySystem:
    llm = llm or make_llm_mock([])
    return MemorySystem(
        embed_fn=stub_embed,
        llm_client=llm,
        default_threshold=threshold,
        dedup_threshold=dedup_threshold,
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestMemorySystemInit:
    def test_default_store_is_vector_store(self):
        m = make_memory()
        assert isinstance(m._store, VectorStore)

    def test_injected_store_is_used(self):
        store = VectorStore()
        m = MemorySystem(embed_fn=stub_embed, llm_client=MagicMock(), vector_store=store)
        assert m._store is store

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            MemorySystem(embed_fn=stub_embed, llm_client=MagicMock(), default_threshold=1.5)
        with pytest.raises(ValueError):
            MemorySystem(embed_fn=stub_embed, llm_client=MagicMock(), dedup_threshold=-0.1)

    def test_query_fn_defaults_to_embed_fn(self):
        m = make_memory()
        assert m._query_fn is m._doc_fn

    def test_asymmetric_query_fn(self):
        query_embed = lambda t: _unit([0.0, 1.0, 0.0])  # noqa: E731
        m = MemorySystem(embed_fn=stub_embed, query_fn=query_embed, llm_client=MagicMock())
        assert m._query_fn is not m._doc_fn


# ---------------------------------------------------------------------------
# save() — no duplicates path
# ---------------------------------------------------------------------------

class TestSaveNoDuplicate:
    def test_save_adds_entry(self):
        m = make_memory()
        m.save("What is the user's name?", "Alice")
        assert len(m) == 1

    def test_save_two_distinct(self):
        m = make_memory()
        m.save("What is the user's name?", "Alice")
        m.save("Unrelated topic", "Some answer")
        assert len(m) == 2

    def test_save_rejects_empty_question(self):
        with pytest.raises(ValueError, match="question"):
            make_memory().save("", "Alice")

    def test_save_rejects_empty_answer(self):
        with pytest.raises(ValueError, match="answer"):
            make_memory().save("What is the user's name?", "")

    def test_save_strips_whitespace(self):
        m = make_memory()
        m.save("  What is the user's name?  ", "  Alice  ")
        results = m.get("What is the user's name?")
        assert results[0][1] == "Alice"


# ---------------------------------------------------------------------------
# save() — deduplication path
# ---------------------------------------------------------------------------

class TestSaveDeduplication:
    def test_llm_called_when_similar_exists(self):
        consolidated = [{"question": "What is the user's name?", "answer": "Alice Smith"}]
        llm = make_llm_mock(consolidated)
        m = MemorySystem(
            embed_fn=stub_embed,
            llm_client=llm,
            dedup_threshold=0.4,
        )
        m.save("What is the user's name?", "Alice")
        # Save something semantically very close
        m.save("What is Alice called?", "Alice Smith")
        llm.messages.create.assert_called_once()

    def test_old_entries_replaced_by_consolidated(self):
        consolidated = [{"question": "What is the user's name?", "answer": "Alice Smith"}]
        llm = make_llm_mock(consolidated)
        m = MemorySystem(embed_fn=stub_embed, llm_client=llm, dedup_threshold=0.4)
        m.save("What is the user's name?", "Alice")
        m.save("What is Alice called?", "Alice Smith")
        assert len(m) == 1
        results = m.get("What is the user's name?")
        assert results[0][1] == "Alice Smith"

    def test_llm_not_called_for_unrelated_entry(self):
        llm = make_llm_mock([])
        m = MemorySystem(embed_fn=stub_embed, llm_client=llm, dedup_threshold=0.4)
        m.save("What is the user's name?", "Alice")
        m.save("Unrelated topic", "Something else")
        llm.messages.create.assert_not_called()

    def test_embedding_computed_before_deletion(self):
        """If embedding fails during consolidation, the old entries must survive."""
        call_count = 0

        def failing_embed(text: str) -> list[float]:
            nonlocal call_count
            call_count += 1
            # Fail on the third call (which would be re-embedding a consolidated entry)
            if call_count == 3:
                raise RuntimeError("embedding service unavailable")
            return stub_embed(text)

        consolidated = [
            {"question": "What is the user's name?", "answer": "Alice"},
            {"question": "What is Alice called?", "answer": "Alice"},
        ]
        llm = make_llm_mock(consolidated)
        store = VectorStore()
        m = MemorySystem(
            embed_fn=failing_embed,
            llm_client=llm,
            dedup_threshold=0.4,
            vector_store=store,
        )
        m._doc_fn = failing_embed
        store.add("What is the user's name?", "Alice", stub_embed("What is the user's name?"))
        call_count = 1  # reset so next call is #2 (lookup embed) and #3 will fail

        with pytest.raises(RuntimeError, match="embedding service unavailable"):
            m.save("What is Alice called?", "Alice")

        # The original entry must still be in the store
        assert len(m) == 1


# ---------------------------------------------------------------------------
# get()
# ---------------------------------------------------------------------------

class TestGet:
    def test_get_returns_similar(self):
        m = make_memory()
        m.save("What is the user's name?", "Alice")
        results = m.get("What is Alice called?")
        assert len(results) == 1
        assert results[0][1] == "Alice"

    def test_get_returns_empty_below_threshold(self):
        m = make_memory(threshold=0.99)
        m.save("What is the user's name?", "Alice")
        results = m.get("Unrelated topic")
        assert results == []

    def test_get_topk_limits_results(self):
        m = make_memory()
        m.save("What is the user's name?", "Alice")
        m.save("What is the user's name?", "Bob")  # will dedup via LLM, but let's test topk
        # put two distinct entries manually
        m._store.add("Q1", "A1", stub_embed("What is the user's name?"))
        m._store.add("Q2", "A2", stub_embed("What is Alice called?"))
        results = m.get("What is the user's name?", topk=1)
        assert len(results) == 1

    def test_get_rejects_empty_question(self):
        with pytest.raises(ValueError, match="question"):
            make_memory().get("   ")

    def test_get_uses_query_fn(self):
        """query_fn and embed_fn must be called in the correct context."""
        query_calls: list[str] = []
        doc_calls: list[str] = []

        def query_embed(text: str) -> list[float]:
            query_calls.append(text)
            return stub_embed(text)

        def doc_embed(text: str) -> list[float]:
            doc_calls.append(text)
            return stub_embed(text)

        m = MemorySystem(
            embed_fn=doc_embed,
            query_fn=query_embed,
            llm_client=MagicMock(),
        )
        m.save("What is the user's name?", "Alice")
        m.get("What is Alice called?")

        assert "What is the user's name?" in doc_calls
        assert "What is Alice called?" in query_calls
        assert "What is Alice called?" not in doc_calls

    def test_get_custom_threshold(self):
        m = make_memory(threshold=0.5)
        m.save("What is the user's name?", "Alice")
        # Use a very tight threshold to suppress the match
        results = m.get("What is Alice called?", threshold=0.9999)
        assert results == []


# ---------------------------------------------------------------------------
# _parse_qa_json
# ---------------------------------------------------------------------------

class TestParseQaJson:
    fallback = ("fallback_q", "fallback_a")

    def _parse(self, text: str) -> list[tuple[str, str]]:
        return MemorySystem._parse_qa_json(text, self.fallback)

    def test_valid_json(self):
        result = self._parse('[{"question": "Q", "answer": "A"}]')
        assert result == [("Q", "A")]

    def test_multiple_entries(self):
        result = self._parse('[{"question":"Q1","answer":"A1"},{"question":"Q2","answer":"A2"}]')
        assert result == [("Q1", "A1"), ("Q2", "A2")]

    def test_strips_markdown_fences(self):
        result = self._parse('```json\n[{"question":"Q","answer":"A"}]\n```')
        assert result == [("Q", "A")]

    def test_strips_plain_fences(self):
        result = self._parse('```\n[{"question":"Q","answer":"A"}]\n```')
        assert result == [("Q", "A")]

    def test_invalid_json_returns_fallback(self):
        assert self._parse("not json") == [self.fallback]

    def test_empty_array_returns_fallback(self):
        assert self._parse("[]") == [self.fallback]

    def test_missing_question_key_skipped(self):
        result = self._parse('[{"answer":"A"}]')
        assert result == [self.fallback]

    def test_empty_question_skipped(self):
        result = self._parse('[{"question": "  ", "answer": "A"}]')
        assert result == [self.fallback]

    def test_non_dict_items_skipped(self):
        result = self._parse('[42, {"question":"Q","answer":"A"}]')
        assert result == [("Q", "A")]

    def test_no_array_returns_fallback(self):
        assert self._parse('{"question":"Q","answer":"A"}') == [self.fallback]


# ---------------------------------------------------------------------------
# __len__ and __repr__
# ---------------------------------------------------------------------------

class TestDunderMethods:
    def test_len_empty(self):
        assert len(make_memory()) == 0

    def test_len_after_save(self):
        m = make_memory()
        m.save("What is the user's name?", "Alice")
        assert len(m) == 1

    def test_repr_contains_model(self):
        m = make_memory()
        assert "claude" in repr(m)

    def test_repr_contains_threshold(self):
        m = MemorySystem(embed_fn=stub_embed, llm_client=MagicMock(), default_threshold=0.8)
        assert "0.8" in repr(m)
