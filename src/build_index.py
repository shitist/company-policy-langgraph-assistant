from __future__ import annotations

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import List

import chromadb
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.chunk_docs import MarkdownChunk, chunk_documents
from src.load_docs import DEFAULT_DATA_DIR, PROJECT_ROOT, load_policy_documents


COLLECTION_NAME = "company_policy_synthetic_v2"
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "chroma_db"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_DOWNLOAD_TIMEOUT_SECONDS = 180


class EmbeddingModelNotReadyError(RuntimeError):
    """Raised when a query is attempted before the local embedding model is ready."""


class EmbeddingModelDownloadError(RuntimeError):
    """Raised when the explicit embedding-model initialization fails."""


def load_environment() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except Exception:
        return


def get_embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def find_cached_embedding_model(model_name: str | None = None) -> str | None:
    requested_model = model_name or get_embedding_model_name()
    local_path = Path(requested_model).expanduser()
    if local_path.exists():
        return str(local_path.resolve())

    try:
        return snapshot_download(repo_id=requested_model, local_files_only=True)
    except LocalEntryNotFoundError:
        return None


def resolve_embedding_model(model_name: str | None = None) -> str:
    requested_model = model_name or get_embedding_model_name()
    cached_model = find_cached_embedding_model(requested_model)
    if cached_model:
        return cached_model
    raise EmbeddingModelNotReadyError(
        f"Embedding model '{requested_model}' is not available locally. "
        "Initialize it explicitly before asking questions."
    )


def embedding_model_is_ready(model_name: str | None = None) -> bool:
    return find_cached_embedding_model(model_name) is not None


def initialize_embedding_model(
    model_name: str | None = None,
    timeout_seconds: int | None = None,
) -> str:
    requested_model = model_name or get_embedding_model_name()
    cached_model = find_cached_embedding_model(requested_model)
    if cached_model:
        return cached_model

    timeout = timeout_seconds or int(
        os.getenv("EMBEDDING_DOWNLOAD_TIMEOUT_SECONDS", str(DEFAULT_DOWNLOAD_TIMEOUT_SECONDS))
    )
    command = [sys.executable, "-m", "src.download_embedding", requested_model]
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise EmbeddingModelDownloadError(
            f"Embedding model download exceeded the {timeout}-second limit and was stopped."
        ) from exc

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "unknown download error").strip()
        detail = detail.splitlines()[-1][:240] if detail else "unknown download error"
        raise EmbeddingModelDownloadError(f"Embedding model download failed: {detail}")

    cached_model = find_cached_embedding_model(requested_model)
    if not cached_model:
        raise EmbeddingModelDownloadError(
            "The download process completed, but no local model snapshot was found."
        )
    get_embedding_function.cache_clear()
    return cached_model


@lru_cache(maxsize=2)
def get_embedding_function(model_name: str | None = None) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=resolve_embedding_model(model_name),
        encode_kwargs={"normalize_embeddings": True},
    )


def get_chroma_client(persist_path: Path | str = DEFAULT_CHROMA_PATH) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(persist_path))


def collection_is_ready(
    persist_path: Path | str = DEFAULT_CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
) -> bool:
    try:
        return get_chroma_client(persist_path).get_collection(collection_name).count() > 0
    except Exception:
        return False


def get_vector_store(
    persist_path: Path | str = DEFAULT_CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_function(),
        persist_directory=str(persist_path),
        collection_metadata={"hnsw:space": "cosine"},
    )


def rebuild_index(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    persist_path: Path | str = DEFAULT_CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
) -> int:
    load_environment()
    documents = load_policy_documents(data_dir)
    chunks = chunk_documents(documents)
    client = get_chroma_client(persist_path)

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    if not chunks:
        return 0

    vector_store = get_vector_store(persist_path=persist_path, collection_name=collection_name)
    documents = [
        Document(page_content=chunk.text, metadata=dict(chunk.metadata), id=chunk.id)
        for chunk in chunks
    ]
    vector_store.add_documents(
        documents=documents,
        ids=[chunk.id for chunk in chunks],
    )
    return len(chunks)


def preview_chunks(data_dir: Path | str = DEFAULT_DATA_DIR) -> List[MarkdownChunk]:
    return chunk_documents(load_policy_documents(data_dir))


def main() -> None:
    count = rebuild_index()
    print(f"Built Chroma collection '{COLLECTION_NAME}' with {count} chunks.")


if __name__ == "__main__":
    main()
