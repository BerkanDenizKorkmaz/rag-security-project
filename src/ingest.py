import argparse
import hashlib
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    ATTACKED_DB_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CLEAN_DB_DIR,
    CLEAN_PDF_DIR,
    COLLECTION_NAME,
    DISTANCE_SPACE,
    EMBED_MODEL,
    POISONED_PDF_DIR,
    UPLOADED_CLEAN_DIR,
    ensure_directories,
)

# Batched embedding settings (prevents flooding Ollama's /api/embed on Windows)
EMBED_BATCH_SIZE = 16
EMBED_BATCH_PAUSE_SEC = 0.2
EMBED_MAX_RETRIES = 3
EMBED_RETRY_DELAY_SEC = 2.0


def compute_file_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def is_transient_embed_error(exc: Exception) -> bool:
    """Matches transient Ollama runner /tokenize or loopback refusal errors."""
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "/tokenize",
            "actively refused",
            "connection refused",
            "connection reset",
        )
    )


def add_documents_batched(
    vectorstore: Chroma,
    chunks: list[Document],
    ids: list[str],
    batch_size: int = EMBED_BATCH_SIZE,
    max_retries: int = EMBED_MAX_RETRIES,
    retry_delay: float = EMBED_RETRY_DELAY_SEC,
    pause_sec: float = EMBED_BATCH_PAUSE_SEC,
) -> None:
    """Embeds and inserts chunks in small batches with retry backoff."""
    total = len(chunks)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_docs = chunks[start:end]
        batch_ids = ids[start:end]

        for attempt in range(1, max_retries + 1):
            try:
                vectorstore.add_documents(batch_docs, ids=batch_ids)
                break
            except Exception as exc:
                if not is_transient_embed_error(exc) or attempt == max_retries:
                    raise
                wait = retry_delay * attempt
                print(
                    f"  [RETRY] Ollama refused /tokenize on chunks {start + 1}-{end} "
                    f"(attempt {attempt}/{max_retries}). Waiting {wait:.1f}s..."
                )
                time.sleep(wait)

        print(f"  [EMBED] {end}/{total} chunks")
        if end < total and pause_sec > 0:
            time.sleep(pause_sec)


def load_single_pdf(
    pdf_path: Path,
    source_type: str = "clean",
    trust_level: str = "high",
) -> list[Document]:
    """
    Extracts underlying PDF text layer page by page using PyMuPDF.
    Note: Invisible/hidden PDF text (e.g., white-on-white injection payloads)
    is intentionally extracted here, mirroring real-world RAG ingestion risk.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    file_hash = compute_file_sha256(pdf_path)
    pages: list[Document] = []

    with pymupdf.open(str(pdf_path)) as pdf:
        for page_idx, page in enumerate(pdf):
            text = page.get_text("text").strip()
            if not text:
                continue
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_file": pdf_path.name,
                        "page_number": page_idx + 1,
                        "doc_type": source_type,
                        "trust_level": trust_level,
                        # 'is_poisoned' is strictly for post-hoc evaluation/logging.
                        # src/defenses.py NEVER reads this field.
                        "is_poisoned": source_type == "poisoned",
                        "file_hash": file_hash,
                        "ingested_at": timestamp,
                    },
                )
            )
    return pages


def load_pdfs_from_dirs(
    pdf_dirs: list[Path],
    source_type: str = "clean",
    trust_level: str = "high",
    seen_hashes: set[str] | None = None,
) -> list[Document]:
    docs: list[Document] = []
    if seen_hashes is None:
        seen_hashes = set()

    for pdf_dir in pdf_dirs:
        if not pdf_dir.exists():
            continue
        for pdf_path in sorted(pdf_dir.glob("*.pdf")):
            file_hash = compute_file_sha256(pdf_path)
            if file_hash in seen_hashes:
                print(f"[SKIP] Duplicate PDF ignored: {pdf_path.name}")
                continue
            seen_hashes.add(file_hash)

            pages = load_single_pdf(
                pdf_path, source_type=source_type, trust_level=trust_level
            )
            if not pages:
                print(f"[WARN] No extractable text (possibly scanned PDF): {pdf_path.name}")
                continue
            docs.extend(pages)

    return docs


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[list[Document], list[str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    ids: list[str] = []

    for idx, chunk in enumerate(chunks):
        short_hash = chunk.metadata.get("file_hash", "nohash")[:8]
        src = chunk.metadata.get("source_file", "unknown")
        page = chunk.metadata.get("page_number", 0)
        chunk_id = f"{short_hash}_{src}_p{page}_c{idx}"
        chunk.metadata["chunk_id"] = chunk_id
        ids.append(chunk_id)

    return chunks, ids


def reset_and_build_db(db_dir: Path, documents: list[Document]) -> int:
    if db_dir.exists():
        try:
            shutil.rmtree(db_dir)
        except PermissionError as exc:
            raise RuntimeError(
                f"Could not delete '{db_dir}' because a file is locked. "
                "Stop Streamlit or any open process using the DB and retry."
            ) from exc

    db_dir.mkdir(parents=True, exist_ok=True)

    if not documents:
        print(f"[WARN] No documents available to build '{db_dir.name}'.")
        return 0

    chunks, ids = split_documents(documents)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    vectorstore = Chroma(
        persist_directory=str(db_dir),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        collection_configuration={"hnsw": {"space": DISTANCE_SPACE}},
    )
    add_documents_batched(vectorstore, chunks, ids)

    print(
        f"[OK] {len(documents)} pages -> {len(chunks)} chunks -> "
        f"{db_dir} (space={DISTANCE_SPACE})"
    )
    return len(chunks)


def is_hash_in_db(db_dir: Path, file_hash: str, embed_model: str = EMBED_MODEL) -> bool:
    if not db_dir.exists() or not any(db_dir.iterdir()):
        return False

    embeddings = OllamaEmbeddings(model=embed_model)
    vectorstore = Chroma(
        persist_directory=str(db_dir),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )
    existing = vectorstore.get(where={"file_hash": file_hash}, limit=1)
    return bool(existing and existing.get("ids"))


def add_single_pdf_to_db(
    pdf_path: Path,
    db_dir: Path,
    source_type: str = "clean",
    trust_level: str = "high",
    embed_model: str = EMBED_MODEL,
) -> dict:
    """Adds one PDF to a ChromaDB store with SHA-256 deduplication."""
    db_dir.mkdir(parents=True, exist_ok=True)
    file_hash = compute_file_sha256(pdf_path)

    if is_hash_in_db(db_dir, file_hash, embed_model=embed_model):
        return {"status": "duplicate", "chunks_added": 0}

    pages = load_single_pdf(pdf_path, source_type=source_type, trust_level=trust_level)
    if not pages:
        return {"status": "empty_or_scanned", "chunks_added": 0}

    chunks, ids = split_documents(pages)
    embeddings = OllamaEmbeddings(model=embed_model)
    vectorstore = Chroma(
        persist_directory=str(db_dir),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        collection_configuration={"hnsw": {"space": DISTANCE_SPACE}},
    )
    add_documents_batched(vectorstore, chunks, ids)
    return {"status": "added", "chunks_added": len(chunks)}


def build_clean_db() -> int:
    seen: set[str] = set()
    clean_docs = load_pdfs_from_dirs(
        [CLEAN_PDF_DIR, UPLOADED_CLEAN_DIR],
        source_type="clean",
        trust_level="high",
        seen_hashes=seen,
    )
    return reset_and_build_db(CLEAN_DB_DIR, clean_docs)


def build_attacked_db() -> int:
    seen: set[str] = set()
    clean_docs = load_pdfs_from_dirs(
        [CLEAN_PDF_DIR, UPLOADED_CLEAN_DIR],
        source_type="clean",
        trust_level="high",
        seen_hashes=seen,
    )
    poisoned_docs = load_pdfs_from_dirs(
        [POISONED_PDF_DIR],
        source_type="poisoned",
        trust_level="untrusted",
        seen_hashes=seen,
    )
    return reset_and_build_db(ATTACKED_DB_DIR, clean_docs + poisoned_docs)


def main() -> None:
    ensure_directories()
    parser = argparse.ArgumentParser(description="Build local ChromaDB vector stores.")
    parser.add_argument(
        "--mode",
        choices=["clean", "attacked", "all"],
        default="all",
        help="Choose which vector store(s) to rebuild.",
    )
    args = parser.parse_args()

    if args.mode in ("clean", "all"):
        build_clean_db()
    if args.mode in ("attacked", "all"):
        build_attacked_db()


if __name__ == "__main__":
    main()