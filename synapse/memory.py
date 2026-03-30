"""
Semantic Q&A memory system for AI agents.

Memories are stored as question-answer pairs and retrieved by semantic
similarity. On save, existing similar entries are surfaced and an LLM
consolidates them with the new entry — keeping the store compact and
up-to-date rather than accumulating stale duplicates.
"""

import json
import logging
import re
from typing import Callable, Optional

import anthropic

from .vector_store import BaseVectorStore, MemoryEntry, VectorStore

logger = logging.getLogger(__name__)

# Type alias — any callable that maps a string to a float embedding vector.
EmbedFn = Callable[[str], list[float]]


class MemorySystem:
    """
    Semantic key-value store where keys are natural-language questions.

    Example::

        import anthropic
        from synapse import MemorySystem, VectorStore
        from synapse.embeddings import sentence_transformer_embedder, voyage_embedder

        llm = anthropic.Anthropic()

        # Symmetric: same function for storage and retrieval
        embed = sentence_transformer_embedder()
        memory = MemorySystem(embed_fn=embed, llm_client=llm)

        # Asymmetric: separate document and query embedders (e.g. Voyage AI)
        doc_embed   = voyage_embedder(api_key="...", input_type="document")
        query_embed = voyage_embedder(api_key="...", input_type="query")
        memory = MemorySystem(embed_fn=doc_embed, query_fn=query_embed, llm_client=llm)

        store = VectorStore(persist_path="memory.json")
        memory = MemorySystem(embed_fn=embed, llm_client=llm, vector_store=store)

        memory.save("What is the user's name?", "Alice")
        results = memory.get("What is Alice called?")
        # [("What is the user's name?", "Alice")]
    """

    def __init__(
        self,
        embed_fn: EmbedFn,
        llm_client: anthropic.Anthropic,
        model: str = "claude-opus-4-6",
        default_threshold: float = 0.75,
        dedup_threshold: float = 0.5,
        query_fn: Optional[EmbedFn] = None,
        vector_store: Optional[BaseVectorStore] = None,
    ):
        """
        Args:
            embed_fn: Embeds documents (used in ``save``). See
                      ``synapse.embeddings`` for ready-made factories.
            llm_client: Anthropic client used for deduplication.
            model: Claude model used for deduplication.
            default_threshold: Minimum cosine similarity for ``get()`` results.
                               Range 0–1; higher = stricter. Default 0.75.
            dedup_threshold: Similarity threshold passed to
                             ``vector_store.lookup`` during ``save()``.
                             Lower than ``default_threshold`` to cast a wider
                             net when hunting for duplicates. Default 0.5.
            query_fn: Embeds queries (used in ``get``). Pass a separate
                      function when using asymmetric embedding models such as
                      Voyage AI. Defaults to ``embed_fn`` when omitted.
            vector_store: Any object satisfying ``BaseVectorStore``.
                          Defaults to a fresh in-memory ``VectorStore``.
        """
        if not (0.0 <= default_threshold <= 1.0):
            raise ValueError(f"default_threshold must be in [0, 1], got {default_threshold}")
        if not (0.0 <= dedup_threshold <= 1.0):
            raise ValueError(f"dedup_threshold must be in [0, 1], got {dedup_threshold}")

        self._doc_fn: EmbedFn = embed_fn
        self._query_fn: EmbedFn = query_fn if query_fn is not None else embed_fn
        self.llm = llm_client
        self.model = model
        self.default_threshold = default_threshold
        self.dedup_threshold = dedup_threshold
        self._store: BaseVectorStore = (
            vector_store if vector_store is not None else VectorStore()
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(
        self,
        question: str,
        topk: int = 5,
        threshold: Optional[float] = None,
    ) -> list[tuple[str, str]]:
        """
        Return the top-k stored Q&A pairs most similar to *question*.

        Args:
            question: Natural-language query.
            topk: Maximum number of results.
            threshold: Minimum cosine similarity. Defaults to
                       ``self.default_threshold``.

        Returns:
            List of ``(question, answer)`` tuples ordered by similarity,
            most similar first. Empty when nothing exceeds the threshold.
        """
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        effective_threshold = threshold if threshold is not None else self.default_threshold
        embedding = self._query_fn(question)
        results = self._store.search(embedding, topk=topk, threshold=effective_threshold)
        return [(r.entry.question, r.entry.answer) for r in results]

    def save(self, question: str, answer: str) -> None:
        """
        Store a Q&A pair with LLM-based deduplication.

        Steps:
        1. Embed *question* with the document embedder and call
           ``vector_store.lookup`` to find candidates using ``dedup_threshold``.
        2. If candidates exist, pass them and the new pair to the LLM, which
           returns a consolidated list.
        3. Pre-compute embeddings for all consolidated entries.
        4. Only after all embeddings succeed: delete old entries, insert new.

        Steps 3 and 4 ensure the store is never left in a partially-updated
        state due to an embedding failure.

        Args:
            question: The question to store.
            answer: The answer to store.
        """
        question = question.strip()
        answer = answer.strip()
        if not question:
            raise ValueError("question must not be empty")
        if not answer:
            raise ValueError("answer must not be empty")

        doc_embedding = self._doc_fn(question)
        similar = self._store.lookup(doc_embedding, topk=5, threshold=self.dedup_threshold)

        if not similar:
            self._store.add(question, answer, doc_embedding)
            return

        consolidated = self._deduplicate(
            new_qa=(question, answer),
            existing=[r.entry for r in similar],
        )

        # --- Phase 1: compute all embeddings before touching the store ---
        # Reuse the original embedding when the question is returned unchanged.
        embedding_cache: dict[str, list[float]] = {question: doc_embedding}
        new_entries: list[tuple[str, str, list[float]]] = []
        for q, a in consolidated:
            emb = embedding_cache.get(q) or self._doc_fn(q)
            embedding_cache[q] = emb
            new_entries.append((q, a, emb))

        # --- Phase 2: mutate the store only after all embeddings succeeded ---
        for result in similar:
            self._store.delete(result.entry.id)
        for q, a, emb in new_entries:
            self._store.add(q, a, emb)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _deduplicate(
        self,
        new_qa: tuple[str, str],
        existing: list[MemoryEntry],
    ) -> list[tuple[str, str]]:
        """Ask the LLM to consolidate *new_qa* with *existing* entries."""
        existing_text = "\n".join(
            f"{i + 1}. Q: {e.question}\n   A: {e.answer}"
            for i, e in enumerate(existing)
        )

        prompt = (
            "You manage a memory store of question-answer pairs for an AI agent.\n\n"
            f"A new memory is being added:\n"
            f"  Q: {new_qa[0]}\n"
            f"  A: {new_qa[1]}\n\n"
            f"Semantically similar memories already in the store:\n{existing_text}\n\n"
            "Produce the final consolidated set of Q&A pairs following these rules:\n"
            "- Merge entries that ask essentially the same question into one "
            "(use the most complete/accurate answer, incorporating newer information).\n"
            "- Keep entries that cover genuinely distinct information as separate items.\n"
            "- The new memory's information takes precedence when it conflicts with "
            "older entries (it may be an update).\n"
            "- Do not invent information not present in the inputs.\n\n"
            'Reply with ONLY a JSON array — no prose, no markdown fences. '
            'Example: [{"question": "...", "answer": "..."}]'
        )

        try:
            response = self.llm.messages.create(
                model=self.model,
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.APIError as exc:
            logger.warning("LLM deduplication call failed (%s); keeping new entry only.", exc)
            return [new_qa]

        text = next(
            (b.text for b in response.content if b.type == "text"),
            None,
        )
        if text is None:
            logger.warning("LLM returned no text block; keeping new entry only.")
            return [new_qa]

        return self._parse_qa_json(text, fallback=new_qa)

    @staticmethod
    def _parse_qa_json(
        text: str,
        fallback: tuple[str, str],
    ) -> list[tuple[str, str]]:
        """
        Parse a JSON array of ``{question, answer}`` objects from *text*.

        Falls back to ``[fallback]`` on any parse error so ``save()`` never
        silently drops the new entry. Note: this means any existing similar
        entries that were already deleted will not be restored — callers must
        guarantee the LLM call succeeds before deleting (which ``save`` does).
        """
        text = text.strip()

        # Strip optional markdown code fences (```json ... ``` or ``` ... ```)
        fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()

        # Locate the outermost JSON array
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1:
            logger.warning("LLM response contained no JSON array; using fallback.")
            return [fallback]

        try:
            parsed = json.loads(text[start: end + 1])
        except (json.JSONDecodeError, ValueError):
            logger.warning("Failed to parse LLM JSON response; using fallback.")
            return [fallback]

        result: list[tuple[str, str]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            q = str(item.get("question", "")).strip()
            a = str(item.get("answer", "")).strip()
            if q and a:
                result.append((q, a))

        if not result:
            logger.warning("LLM returned empty Q&A list; using fallback.")
            return [fallback]

        return result

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return (
            f"MemorySystem(entries={len(self)}, model={self.model!r}, "
            f"threshold={self.default_threshold}, dedup_threshold={self.dedup_threshold})"
        )
