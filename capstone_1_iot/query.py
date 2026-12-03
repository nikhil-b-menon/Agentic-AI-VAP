"""Capstone 1 (IoT Fleet): Query the iot_specs ChromaDB collection in capstone_memory."""

from __future__ import annotations

import argparse
from pathlib import Path
import chromadb

try:
    from .ingest import ingest_domain_kb
except ImportError:
    from ingest import ingest_domain_kb

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTION = "What are the MOSFET overvoltage and thermal derating limits?"


def query_iot_specs(
    question: str = DEFAULT_QUESTION,
    data_dir: Path | None = None,
    db_dir: Path | None = None,
    top_k: int = 4,
) -> list[dict]:
    """Query capstone_memory/iot_specs, auto-ingesting domain specs if empty."""
    if not question.strip():
        return []
    data_dir = data_dir or (BASE_DIR / "data")
    db_dir = db_dir or (BASE_DIR / "capstone_memory")
    db_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(db_dir))
    col = client.get_or_create_collection("iot_specs")
    if col.count() == 0:
        ingest_domain_kb(data_dir=data_dir, db_dir=db_dir)
        col = client.get_or_create_collection("iot_specs")

    count = col.count()
    if count == 0:
        return []

    res = col.query(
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Capstone 1 iot_specs in capstone_memory.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    hits = query_iot_specs(args.question, top_k=args.top_k)
    print(f"Top {len(hits)} IoT spec rules for: {args.question}")
    for idx, hit in enumerate(hits, start=1):
        print(f"{idx}. [{hit['source']}] (dist={hit['distance']}): {hit['text']}")


if __name__ == "__main__":
    main()
