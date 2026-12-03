"""Query ./chroma_db (iot_specs) with strict in-domain / out-of-domain gating."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import chromadb
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "iot_specs"
DEFAULT_QUESTION = "What are the MOSFET overvoltage and thermal derating limits?"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
OUT_OF_DOMAIN_MSG = (
    "I cannot answer this question because it is not covered in the provided documents (out of domain)."
)
L2_DISTANCE_CUTOFF = 1.35
COSINE_DISTANCE_CUTOFF = 0.60


def retrieve_specs(
    question: str,
    db_dir: Path = DEFAULT_DB_DIR,
    top_k: int = 4,
    collection_name: str = COLLECTION_NAME,
) -> tuple[list[dict], bool]:
    """Query ./chroma_db and return (chunks, is_in_domain)."""
    if not question.strip() or not db_dir.exists():
        return [], False

    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)
    count = collection.count()
    if count == 0:
        return [], False

    space = str((collection.metadata or {}).get("hnsw:space", "l2")).lower()
    cutoff = COSINE_DISTANCE_CUTOFF if space == "cosine" else L2_DISTANCE_CUTOFF

    res = collection.query(
        query_texts=[question],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    docs = res["documents"][0] if res.get("documents") else []
    metas = res["metadatas"][0] if res.get("metadatas") else []
    dists = res["distances"][0] if res.get("distances") else []
    if not dists or float(dists[0]) > cutoff:
        return [], False

    hits = [
        {
            "source": (meta or {}).get("source", "unknown"),
            "distance": round(float(dist), 4),
            "text": doc,
        }
        for doc, meta, dist in zip(docs, metas, dists)
        if float(dist) <= cutoff
    ]
    return hits, bool(hits)


def _format_grounded_snippets(chunks: list[dict]) -> str:
    lines = ["Grounded Answer (from retrieved specifications):"]
    for c in chunks:
        lines.append(f"- [{c['source']}] (dist={c['distance']}): {c['text']}")
    return "\n".join(lines)


def synthesize_answer(question: str, chunks: list[dict], mock_llm: bool = False) -> str:
    """Answer using Groq strictly from context if key is set, else return grounded snippets."""
    if not chunks:
        return OUT_OF_DOMAIN_MSG

    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if mock_llm or not api_key or api_key == "gsk_replace_with_your_real_key":
        return _format_grounded_snippets(chunks)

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
                            "Answer ONLY using the provided specification context. "
                            "Cite source filenames in brackets (e.g., [mosfet_limits.md]). "
                            f"If the context does not answer the question, reply verbatim: {OUT_OF_DOMAIN_MSG}"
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
        return _format_grounded_snippets(chunks)


def _resolve_question(args: argparse.Namespace) -> str:
    if args.query:
        return args.query.strip()
    if args.question:
        return " ".join(args.question).strip()
    if not sys.stdin.isatty():
        stdin_text = sys.stdin.read().strip()
        if stdin_text:
            return stdin_text
    return DEFAULT_QUESTION


def main() -> None:
    parser = argparse.ArgumentParser(description="Query IoT specs from ./chroma_db.")
    parser.add_argument("question", nargs="*", help="Question text (optional positional args)")
    parser.add_argument("-q", "--query", type=str, default=None, help="Question text")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--mock-llm", action="store_true")
    args = parser.parse_args()

    question = _resolve_question(args)
    chunks, in_domain = retrieve_specs(question, db_dir=args.db_dir, top_k=args.top_k)
    if not in_domain:
        print(OUT_OF_DOMAIN_MSG)
        return

    print(f"Retrieved {len(chunks)} chunks for: {question}")
    for c in chunks:
        print(f" - [{c['source']}] (dist={c['distance']}): {c['text']}")
    print("\n" + synthesize_answer(question, chunks, mock_llm=args.mock_llm))


if __name__ == "__main__":
    main()
