"""
Embedding function factories.

Each factory returns a callable ``(str) -> list[float]`` suitable for use
as ``embed_fn`` or ``query_fn`` in ``MemorySystem``.

Asymmetric embedding (Voyage AI)
---------------------------------
Voyage AI achieves better retrieval quality when documents and queries are
embedded with different ``input_type`` values. Create two embedders and pass
them separately::

    from synapse.embeddings import voyage_embedder
    from synapse import MemorySystem

    doc_embed   = voyage_embedder(api_key="...", input_type="document")
    query_embed = voyage_embedder(api_key="...", input_type="query")

    memory = MemorySystem(
        embed_fn=doc_embed,
        query_fn=query_embed,
        llm_client=client,
    )

Symmetric embedding (sentence-transformers, OpenAI)
-----------------------------------------------------
When asymmetry is not needed, pass a single embedder as ``embed_fn`` and omit
``query_fn``; ``MemorySystem`` will use the same function for both paths::

    from synapse.embeddings import sentence_transformer_embedder

    embed = sentence_transformer_embedder()
    memory = MemorySystem(embed_fn=embed, llm_client=client)
"""

from typing import Callable

EmbedFn = Callable[[str], list[float]]


def voyage_embedder(
    api_key: str,
    model: str = "voyage-3",
    input_type: str = "document",
) -> EmbedFn:
    """
    Embedding function backed by Voyage AI.

    Args:
        api_key: Voyage AI API key. Fetch from an environment variable or
                 secrets manager — do not hardcode.
        model: Voyage model name (e.g. ``"voyage-3"``, ``"voyage-3-lite"``).
        input_type: ``"document"`` when embedding entries to be stored;
                    ``"query"`` when embedding search queries.
                    Using the correct type significantly improves retrieval
                    quality for asymmetric retrieval tasks.

    Returns:
        Callable that embeds a single non-empty string.

    Raises:
        ImportError: If the ``voyageai`` package is not installed.
        ValueError: If *text* is empty or whitespace-only.
    """
    if not api_key or not api_key.strip():
        raise ValueError("voyage api_key must not be empty")

    try:
        import voyageai
    except ImportError:
        raise ImportError(
            "voyageai package required: pip install voyageai"
        ) from None

    _client = voyageai.Client(api_key=api_key)

    def embed(text: str) -> list[float]:
        text = text.strip()
        if not text:
            raise ValueError("embed input must not be empty or whitespace-only")
        result = _client.embed([text], model=model, input_type=input_type)
        embeddings = result.embeddings
        if not embeddings:
            raise RuntimeError(
                f"Voyage AI returned an empty embeddings list for model={model!r}"
            )
        return [float(v) for v in embeddings[0]]

    return embed


def sentence_transformer_embedder(
    model_name: str = "all-MiniLM-L6-v2",
    normalize: bool = True,
) -> EmbedFn:
    """
    Embedding function backed by sentence-transformers (runs locally).

    Args:
        model_name: Any model from huggingface.co/sentence-transformers.
                    ``"all-MiniLM-L6-v2"`` is small and fast (384-dim).
                    ``"all-mpnet-base-v2"`` is larger and more accurate (768-dim).
        normalize: Pre-normalize embeddings to unit length. Recommended —
                   the ``VectorStore`` normalizes internally anyway, so this
                   avoids redundant work and guarantees the embedder always
                   returns unit vectors.

    Returns:
        Callable that embeds a single non-empty string.

    Raises:
        ImportError: If ``sentence-transformers`` is not installed.
        ValueError: If *text* is empty or whitespace-only.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers package required: "
            "pip install sentence-transformers"
        ) from None

    _model = SentenceTransformer(model_name)

    def embed(text: str) -> list[float]:
        text = text.strip()
        if not text:
            raise ValueError("embed input must not be empty or whitespace-only")
        vec = _model.encode(text, normalize_embeddings=normalize, convert_to_numpy=True)
        return [float(v) for v in vec]

    return embed


def openai_embedder(
    api_key: str,
    model: str = "text-embedding-3-small",
) -> EmbedFn:
    """
    Embedding function backed by OpenAI.

    Args:
        api_key: OpenAI API key. Fetch from an environment variable or
                 secrets manager — do not hardcode.
        model: OpenAI embedding model name.

    Returns:
        Callable that embeds a single non-empty string.

    Raises:
        ImportError: If the ``openai`` package is not installed.
        ValueError: If *text* is empty or whitespace-only, or api_key is blank.
    """
    if not api_key or not api_key.strip():
        raise ValueError("openai api_key must not be empty")

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai") from None

    _client = OpenAI(api_key=api_key)

    def embed(text: str) -> list[float]:
        text = text.strip()
        if not text:
            raise ValueError("embed input must not be empty or whitespace-only")
        response = _client.embeddings.create(input=text, model=model)
        data = response.data
        if not data:
            raise RuntimeError(
                f"OpenAI returned an empty data list for model={model!r}"
            )
        return [float(v) for v in data[0].embedding]

    return embed
