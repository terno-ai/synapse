"""
Synapse memory system — runnable demo.

Requires:
    pip install anthropic numpy sentence-transformers

Set ANTHROPIC_API_KEY in your environment before running.
"""

import os
import anthropic

from synapse import MemorySystem, VectorStore
from synapse.embeddings import sentence_transformer_embedder


def main():
    # ------------------------------------------------------------------ setup
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    embed = sentence_transformer_embedder("all-MiniLM-L6-v2")

    # The vector store is configured and injected separately.
    # Swap VectorStore for any BaseVectorStore implementation.
    store = VectorStore(persist_path="memory_store.json")  # omit path for in-memory

    memory = MemorySystem(
        embed_fn=embed,
        llm_client=client,
        model="claude-opus-4-6",
        default_threshold=0.70,   # similarity needed to surface a result in get()
        dedup_threshold=0.50,     # wider net used by save() when hunting duplicates
        vector_store=store,
        # query_fn=query_embed,   # uncomment for asymmetric embedders (e.g. Voyage AI)
    )

    print("=== Synapse Memory Demo ===\n")

    # ------------------------------------------------------------------ save
    print("Saving memories...")
    memory.save("What is the user's name?", "Alice")
    memory.save("What programming language does the user prefer?", "Python")
    memory.save("What is Alice's favorite color?", "Blue")
    print(f"  Store size: {len(memory)} entries\n")

    # ------------------------------------------------------------------ dedup: update
    # Saving a semantically overlapping entry → LLM merges it with the existing one.
    print("Saving an update (triggers LLM deduplication)...")
    memory.save(
        "What language does the user like to code in?",
        "Python 3.12, with type hints",
    )
    print(f"  Store size after dedup: {len(memory)} entries\n")

    # ------------------------------------------------------------------ get
    print("Querying: 'What coding language does Alice use?'")
    results = memory.get("What coding language does Alice use?", topk=3)
    for q, a in results:
        print(f"  Q: {q}")
        print(f"  A: {a}\n")

    print("Querying: 'Tell me about the user' (broader query)")
    results = memory.get("Tell me about the user", topk=5, threshold=0.40)
    for q, a in results:
        print(f"  Q: {q}")
        print(f"  A: {a}\n")

    # ------------------------------------------------------------------ miss
    print("Querying something not stored: 'What is the capital of France?'")
    results = memory.get("What is the capital of France?")
    print(f"  Results: {results}  (empty — nothing stored about France)\n")

    print(f"Final store size: {len(memory)}")


if __name__ == "__main__":
    main()
