"""Index IoT fleet specification files (.md, .txt, .pdf) into ./chroma_db."""

from __future__ import annotations

import argparse
import hashlib
import re
import zlib
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_KB_DIRS = (
    BASE_DIR / "data",
    BASE_DIR / "capstone_1_iot" / "data",
)
DEFAULT_DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "iot_specs"
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def _extract_pdf_text(path: Path) -> str:
    """Extract text from a PDF using installed libraries or a pure-Python fallback."""
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(path))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception:
            pass

    raw_bytes = path.read_bytes()
    parts: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, flags=re.DOTALL):
        stream = match.group(1)
        try:
            stream = zlib.decompress(stream)
        except Exception:
            pass
        text_literals = re.findall(rb"\(([^()]{3,})\)", stream)
        for lit in text_literals:
            decoded = lit.decode("latin-1", errors="ignore").strip()
            if decoded:
                parts.append(decoded)
    if parts:
        return "\n".join(parts)
    return raw_bytes.decode("latin-1", errors="ignore")


def _read_document_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return _extract_pdf_text(path)
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Split text into bounded rule/paragraph chunks, attaching Markdown section headers."""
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


def _deterministic_chunk_id(source_label: str, idx: int, chunk: str) -> str:
    digest = hashlib.sha256(f"{source_label}::{idx}::{chunk}".encode("utf-8")).hexdigest()
    return digest


def ingest_iot_specs(
    kb_dirs: tuple[Path, ...] | list[Path] = DEFAULT_KB_DIRS,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Scan .md, .txt, and .pdf files across kb_dirs and idempotently upsert into ChromaDB."""
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)

    docs, ids, metas = [], [], []
    seen_ids: set[str] = set()
    for kb_dir in kb_dirs:
        if not kb_dir.is_dir():
            continue
        for path in sorted(kb_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                rel_source = str(path.relative_to(BASE_DIR)).replace("\\", "/")
            except ValueError:
                rel_source = path.name
            text = _read_document_text(path)
            for idx, chunk in enumerate(chunk_text(text)):
                cid = _deterministic_chunk_id(rel_source, idx, chunk)
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                docs.append(chunk)
                ids.append(cid)
                metas.append({"source": path.name, "path": rel_source, "chunk_index": idx})

    existing_ids = set(collection.get().get("ids", []))
    stale_ids = sorted(existing_ids - seen_ids)
    if stale_ids:
        collection.delete(ids=stale_ids)
    if docs:
        collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest IoT specs (.md, .txt, .pdf) into ./chroma_db.")
    parser.add_argument("--kb-dir", type=Path, action="append", dest="kb_dirs", default=None)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    args = parser.parse_args()

    kb_dirs = tuple(args.kb_dirs) if args.kb_dirs else DEFAULT_KB_DIRS
    total = ingest_iot_specs(kb_dirs=kb_dirs, db_dir=args.db_dir)
    print(f"Indexed {total} chunks into {args.db_dir.name} (collection '{COLLECTION_NAME}').")


if __name__ == "__main__":
    main()
