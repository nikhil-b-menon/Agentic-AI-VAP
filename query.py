"""Query ./chroma_db (iot_specs) for MOSFET and thermal derating specifications."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import chromadb
import requests
from dotenv import load_dotenv

from ingest import COLLECTION_NAME, DEFAULT_DB_DIR, DEFAULT_KB_DIR, ingest_iot_specs

DEFAULT_QUESTION = "What are the MOSFET overvoltage and thermal derating limits?"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def retrieve_specs(
    question: str,
    db_dir: Path = DEFAULT_DB_DIR,
    kb_dir: Path = DEFAULT_KB_DIR,
    top_k: int = 4,
    collection_name: str = COLLECTION_NAME,
) -> list[dict]:
    """Query persistent ChromaDB, auto-ingesting if the collection is empty."""
    if not question.strip():
        return []

    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)
    if collection.count() == 0:
        ingest_iot_specs(kb_dir=kb_dir, db_dir=db_dir, collection_name=collection_name)
        collection = client.get_or_create_collection(collection_name)

    count = collection.count()
    if count == 0:
        return []

    res = collection.query(
        query_texts=[question],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "source": (meta or {}).get("source", "unknown"),
            "distance": round(float(dist), 4),
            "text": doc,
        }
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def _deterministic_answer(chunks: list[dict]) -> str:
    lines = ["Grounded Answer (offline spec lookup):"]
    for c in chunks:
        lines.append(f"- [{c['source']}] {c['text']}")
    return "\n".join(lines)


def synthesize_answer(question: str, chunks: list[dict], mock_llm: bool = False) -> str:
    """Generate a concise grounded answer, falling back deterministically if offline/no key."""
    if not chunks:
        return "No matching specifications found in chroma_db."

    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if mock_llm or not api_key or api_key == "gsk_replace_with_your_real_key":
        return _deterministic_answer(chunks)

    context_block = "\n".join(f"[{c['source']}] (dist={c['distance']}): {c['text']}" for c in chunks)
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Answer concisely in 2-4 sentences using ONLY the retrieved specification chunks. "
                            "Cite source filenames in brackets, e.g. [mosfet_limits.md]."
                        ),
                    },
                    {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
                ],
                "temperature": 0.1,
                "max_tokens": 250,
            },
            timeout=20,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return _deterministic_answer(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query IoT specs from ./chroma_db.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--mock-llm", action="store_true")
    args = parser.parse_args()

    chunks = retrieve_specs(args.question, db_dir=args.db_dir, top_k=args.top_k)
    print(f"Retrieved {len(chunks)} chunks for: {args.question}")
    for c in chunks:
        print(f" - [{c['source']}] (dist={c['distance']}): {c['text']}")
    print("\n" + synthesize_answer(args.question, chunks, mock_llm=args.mock_llm))


if __name__ == "__main__":
    main()
