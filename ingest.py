"""Index IoT fleet Markdown specifications from capstone_1_iot/data/ into ./chroma_db."""

from __future__ import annotations

import argparse
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_KB_DIR = BASE_DIR / "capstone_1_iot" / "data"
DEFAULT_DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "iot_specs"


def chunk_markdown(text: str, max_chars: int = 400) -> list[str]:
    """Split Markdown text into rule chunks, attaching section headers to content lines."""
    chunks: list[str] = []
    heading = ""
    for raw_line in text.splitlines():
        clean = " ".join(raw_line.split())
        if not clean:
            continue
        if clean.startswith("#"):
            heading = clean.lstrip("#").strip()
            continue
        if len(clean) <= 10:
            continue
        prefixed = f"{heading}: {clean}" if heading else clean
        if len(prefixed) <= max_chars:
            chunks.append(prefixed)
            continue
        for start in range(0, len(prefixed), max_chars):
            piece = prefixed[start : start + max_chars].strip()
            if piece:
                chunks.append(piece)
    return chunks


def ingest_iot_specs(
    kb_dir: Path = DEFAULT_KB_DIR,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Read all .md files in kb_dir and upsert chunks into persistent ChromaDB."""
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)

    docs, ids, metas = [], [], []
    for path in sorted(kb_dir.glob("*.md")):
        if not path.is_file():
            continue
        for idx, chunk in enumerate(chunk_markdown(path.read_text(encoding="utf-8"))):
            docs.append(chunk)
            ids.append(f"{path.name}::chunk_{idx}")
            metas.append({"source": path.name, "chunk_index": idx})

    existing_ids = set(collection.get().get("ids", []))
    stale_ids = sorted(existing_ids - set(ids))
    if stale_ids:
        collection.delete(ids=stale_ids)
    if docs:
        collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest IoT Markdown specs into ./chroma_db.")
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    args = parser.parse_args()

    total = ingest_iot_specs(args.kb_dir, args.db_dir)
    print(f"Indexed {total} chunks into {args.db_dir.name} (collection '{COLLECTION_NAME}').")


if __name__ == "__main__":
    main()
