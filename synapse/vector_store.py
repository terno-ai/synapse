import uuid
import json
import numpy as np
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable


@dataclass(frozen=True)
class MemoryEntry:
    """
    Immutable value object representing a stored Q&A pair.

    Frozen so that entries held by callers (via SearchResult) cannot
    silently corrupt the store's internal state.
    """
    question: str
    answer: str
    embedding: tuple[float, ...]      # tuple, not list — immutable and hashable
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass(frozen=True)
class SearchResult:
    entry: MemoryEntry
    score: float


@runtime_checkable
class BaseVectorStore(Protocol):
    """
    Protocol any vector store must satisfy to work with MemorySystem.

    ``search`` is the retrieval path (called by MemorySystem.get).
    ``lookup`` is the deduplication-candidate path (called by MemorySystem.save).
    Keeping them separate lets implementations use different indexes or
    thresholds for each concern without changing the caller.

    Default parameter values are intentionally absent from Protocol methods —
    they are an implementation detail of each concrete store, not a contract.
    """

    def add(self, question: str, answer: str, embedding: list[float]) -> str:
        """Persist a Q&A entry and return its unique ID."""
        ...

    def search(
        self,
        embedding: list[float],
        topk: int,
        threshold: float,
    ) -> list[SearchResult]:
        """Return the top-k entries above threshold, ordered by similarity."""
        ...

    def lookup(
        self,
        embedding: list[float],
        topk: int,
        threshold: float,
    ) -> list[SearchResult]:
        """
        Return candidate entries for deduplication.

        Should use a lower threshold than search to cast a wider net —
        better to surface a near-duplicate for LLM review than to miss it.
        """
        ...

    def delete(self, entry_id: str) -> bool:
        """Delete the entry with entry_id. Return True if it existed."""
        ...

    def __len__(self) -> int:
        ...


class VectorStore(BaseVectorStore):
    """
    In-memory vector store with vectorized cosine similarity search
    and optional JSON persistence.

    Entries are stored in a dict for O(1) delete. The normalized embedding
    matrix is built lazily and cached until the store is mutated, so repeated
    searches pay no allocation cost per-entry.

    Persistence uses an atomic write (tmp → rename) to prevent corruption
    from crashes mid-write.

    Not thread-safe. Use an external lock if sharing across threads.
    """

    def __init__(self, persist_path: Optional[str] = None):
        """
        Args:
            persist_path: Optional path to a JSON file. The store is loaded
                          from it on init (if it exists) and written after
                          every mutation. Parent directories are created if
                          needed, but only on the first write.
        """
        self._entries: dict[str, MemoryEntry] = {}   # id -> entry; preserves insertion order
        self._matrix: Optional[np.ndarray] = None    # (n, d) normalized float32, or None
        self._matrix_ids: list[str] = []             # entry IDs parallel to matrix rows
        self._persist_path = Path(persist_path) if persist_path else None

        if self._persist_path and self._persist_path.exists():
            self._load()

    # ------------------------------------------------------------------
    # BaseVectorStore interface
    # ------------------------------------------------------------------

    def add(self, question: str, answer: str, embedding: list[float]) -> str:
        if not embedding:
            raise ValueError("embedding must be non-empty")
        entry = MemoryEntry(
            question=question,
            answer=answer,
            embedding=tuple(float(v) for v in embedding),
        )
        self._entries[entry.id] = entry
        self._invalidate_matrix()
        self._save()
        return entry.id

    def search(
        self,
        embedding: list[float],
        topk: int = 5,
        threshold: float = 0.75,
    ) -> list[SearchResult]:
        """Retrieval path — higher default threshold for precise results."""
        return self._cosine_search(embedding, topk=topk, threshold=threshold)

    def lookup(
        self,
        embedding: list[float],
        topk: int = 5,
        threshold: float = 0.5,
    ) -> list[SearchResult]:
        """
        Deduplication path — lower default threshold to surface near-duplicates
        for LLM review before inserting a new entry.
        """
        return self._cosine_search(embedding, topk=topk, threshold=threshold)

    def delete(self, entry_id: str) -> bool:
        if entry_id not in self._entries:
            return False
        del self._entries[entry_id]
        self._invalidate_matrix()
        self._save()
        return True

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"VectorStore(entries={len(self._entries)})"

    # ------------------------------------------------------------------
    # Matrix cache
    # ------------------------------------------------------------------

    def _invalidate_matrix(self) -> None:
        self._matrix = None
        self._matrix_ids = []

    def _ensure_matrix(self) -> tuple[np.ndarray, list[str]]:
        """Build (or return cached) the normalized embedding matrix."""
        if self._matrix is not None:
            return self._matrix, self._matrix_ids

        ids = list(self._entries.keys())
        vecs = np.array(
            [self._entries[i].embedding for i in ids],
            dtype=np.float32,
        )                                                      # (n, d)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)   # (n, 1)
        zero_mask = np.atleast_1d(norms.squeeze()) < 1e-10   # always 1-D
        if zero_mask.any():
            bad = [ids[i] for i in np.where(zero_mask)[0]]
            raise ValueError(
                f"Zero-magnitude embeddings found for entry IDs: {bad}. "
                "Check your embedding function."
            )
        self._matrix = vecs / norms
        self._matrix_ids = ids
        return self._matrix, self._matrix_ids

    # ------------------------------------------------------------------
    # Search core
    # ------------------------------------------------------------------

    def _cosine_search(
        self,
        embedding: list[float],
        topk: int,
        threshold: float,
    ) -> list[SearchResult]:
        if not self._entries:
            return []
        if topk < 1:
            return []

        matrix, ids = self._ensure_matrix()

        query = np.array(embedding, dtype=np.float32)
        query_norm_val = np.linalg.norm(query)
        if query_norm_val < 1e-10:
            raise ValueError(
                "Query embedding has zero magnitude. "
                "Check your embedding function."
            )
        query = query / query_norm_val

        scores: np.ndarray = matrix @ query            # (n,)
        passing = np.where(scores >= threshold)[0]
        if passing.size == 0:
            return []

        # Sort the passing subset by score descending and take topk
        sub_scores = scores[passing]
        order = np.argsort(sub_scores)[::-1][:topk]

        return [
            SearchResult(
                entry=self._entries[ids[passing[rank]]],
                score=float(sub_scores[rank]),
            )
            for rank in order
        ]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self) -> None:
        if not self._persist_path:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        data = [
            {**asdict(e), "embedding": list(e.embedding)}
            for e in self._entries.values()
        ]
        # Atomic write: write to a sibling .tmp file, then rename.
        # os.replace (Path.replace) is atomic on POSIX; best-effort on Windows.
        tmp = self._persist_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self._persist_path)

    def _load(self) -> None:
        try:
            raw = self._persist_path.read_text(encoding="utf-8")  # type: ignore[union-attr]
            data = json.loads(raw)
            if not isinstance(data, list):
                raise ValueError("expected a JSON array at top level")
            for item in data:
                entry = MemoryEntry(
                    id=str(item["id"]),
                    question=str(item["question"]),
                    answer=str(item["answer"]),
                    embedding=tuple(float(v) for v in item["embedding"]),
                )
                self._entries[entry.id] = entry
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Failed to load memory store from {self._persist_path}: {exc}"
            ) from exc
