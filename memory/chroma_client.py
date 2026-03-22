import uuid
from datetime import datetime
from typing import Optional

import chromadb

from config import CHROMA_DIR

# ── Client ────────────────────────────────────────────────────────────────────
_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

# ── Collections ───────────────────────────────────────────────────────────────
# One collection, memory type stored in metadata for clean retrieval.
_col = _client.get_or_create_collection(
    name="shop_memory",
    metadata={"hnsw:space": "cosine"},
)


# ── Write ─────────────────────────────────────────────────────────────────────
def store(
    content: str,
    memory_type: str,          # "semantic" | "episodic" | "procedural" | "training"
    topic: str,
    metadata: Optional[dict] = None,
) -> str:
    """Write a memory entry. Returns the generated ID."""
    doc_id = str(uuid.uuid4())
    meta = {
        "type": memory_type,
        "topic": topic,
        "date": datetime.now().isoformat(),
        **(metadata or {}),
    }
    _col.add(documents=[content], metadatas=[meta], ids=[doc_id])
    return doc_id


def update(doc_id: str, content: str, metadata: Optional[dict] = None) -> None:
    """Update an existing memory entry by ID."""
    existing = _col.get(ids=[doc_id])
    if not existing["ids"]:
        raise ValueError(f"No memory found with id {doc_id}")
    meta = existing["metadatas"][0]
    meta["last_updated"] = datetime.now().isoformat()
    if metadata:
        meta.update(metadata)
    _col.update(ids=[doc_id], documents=[content], metadatas=[meta])


# ── Read ──────────────────────────────────────────────────────────────────────
def retrieve(
    query: str,
    n_results: int = 5,
    memory_type: Optional[str] = None,
    topic: Optional[str] = None,
) -> list[dict]:
    """
    Semantic search. Returns list of dicts:
      {"id": str, "content": str, "metadata": dict, "distance": float}
    """
    where = {}
    if memory_type and topic:
        where = {"$and": [{"type": {"$eq": memory_type}}, {"topic": {"$eq": topic}}]}
    elif memory_type:
        where = {"type": {"$eq": memory_type}}
    elif topic:
        where = {"topic": {"$eq": topic}}

    try:
        count = _col.count()
    except Exception:
        return []

    if count == 0:
        return []

    n_results = min(n_results, count)
    kwargs = {"query_texts": [query], "n_results": n_results}
    if where:
        kwargs["where"] = where

    try:
        results = _col.query(**kwargs)
    except Exception:
        return []

    out = []
    for i, doc_id in enumerate(results["ids"][0]):
        out.append({
            "id": doc_id,
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })
    return out


def retrieve_by_type(memory_type: str, n_results: int = 10) -> list[dict]:
    """Fetch most recent entries of a given type (no query needed)."""
    results = _col.get(where={"type": {"$eq": memory_type}}, limit=n_results)
    out = []
    for i, doc_id in enumerate(results["ids"]):
        out.append({
            "id": doc_id,
            "content": results["documents"][i],
            "metadata": results["metadatas"][i],
        })
    return out


# ── Convenience wrappers ──────────────────────────────────────────────────────
def store_episodic(event_type: str, summary: str, outcome: str, context: dict) -> str:
    content = (
        f"Event: {event_type}\n"
        f"Summary: {summary}\n"
        f"Outcome: {outcome}\n"
        f"Context: {context}"
    )
    return store(content, "episodic", event_type, {"outcome": outcome})


def store_semantic(topic: str, fact: str, confidence: str = "medium", source: str = "") -> str:
    content = (
        f"Topic: {topic}\n"
        f"Fact: {fact}\n"
        f"Confidence: {confidence}\n"
        f"Source: {source}"
    )
    return store(content, "semantic", topic, {"confidence": confidence})


def store_procedural(name: str, steps: list[str], gotchas: list[str] = None) -> str:
    content = (
        f"Procedure: {name}\n"
        f"Steps:\n" + "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps)) +
        (f"\nGotchas:\n" + "\n".join(f"  - {g}" for g in gotchas) if gotchas else "")
    )
    return store(content, "procedural", name)


def store_training_pair(instruction: str, response: str, agent: str, quality: str = "unverified") -> str:
    content = f"Instruction: {instruction}\nResponse: {response}"
    return store(content, "training", agent, {"quality": quality, "agent": agent})
