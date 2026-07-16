from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

from langchain_core.documents import Document

from src.build_index import (
    COLLECTION_NAME,
    DEFAULT_CHROMA_PATH,
    get_chroma_client,
    get_vector_store,
    rebuild_index,
)


class IndexNotReadyError(RuntimeError):
    """Raised when retrieval is attempted before the local index is initialized."""


def ensure_collection(persist_path: Path | str = DEFAULT_CHROMA_PATH, auto_build: bool = False) -> None:
    client = get_chroma_client(persist_path)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        if not auto_build:
            raise IndexNotReadyError(
                "The local Chroma index is not initialized. Build it before asking questions."
            )
        rebuild_index(persist_path=persist_path)
        collection = client.get_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        if auto_build:
            rebuild_index(persist_path=persist_path)
        else:
            raise IndexNotReadyError(
                "The local Chroma index is empty. Rebuild it before asking questions."
            )


def get_collection(persist_path: Path | str = DEFAULT_CHROMA_PATH, auto_build: bool = True):
    """Compatibility accessor for callers that still need the native Chroma collection."""
    ensure_collection(persist_path=persist_path, auto_build=auto_build)
    return get_chroma_client(persist_path).get_collection(name=COLLECTION_NAME)


def build_category_where(categories: Optional[Sequence[str]]) -> Optional[Dict[str, object]]:
    selected = [category for category in categories or [] if category]
    if not selected:
        return None
    if len(selected) == 1:
        return {"category": selected[0]}
    return {"category": {"$in": selected}}


def tag_matches(metadata: Dict[str, object], selected_role: Optional[str]) -> bool:
    if not selected_role or selected_role == "all":
        return True

    role_tags = str(metadata.get("role_tags", ""))
    department_tags = str(metadata.get("department_tags", ""))
    tags = {tag.strip() for tag in f"{role_tags},{department_tags}".split(",") if tag.strip()}
    return selected_role in tags or "all_staff" in tags


def retrieve_documents(
    question: str,
    categories: Optional[Sequence[str]] = None,
    role_filter: Optional[str] = None,
    top_k: int = 4,
    persist_path: Path | str = DEFAULT_CHROMA_PATH,
) -> List[Document]:
    ensure_collection(persist_path=persist_path, auto_build=False)
    collection = get_chroma_client(persist_path).get_collection(name=COLLECTION_NAME)
    count = collection.count()
    if count == 0:
        return []

    requested = min(max(top_k * 5, top_k), count)
    where = build_category_where(categories)
    vector_store = get_vector_store(persist_path=persist_path)
    results = vector_store.similarity_search_with_score(
        question,
        k=requested,
        filter=where,
    )

    documents: List[Document] = []
    for document, distance in results:
        metadata = dict(document.metadata)
        if not tag_matches(metadata, role_filter):
            continue
        metadata["distance"] = float(distance)
        chunk_id = str(metadata.get("chunk_id") or document.id or "")
        documents.append(
            Document(
                id=chunk_id,
                page_content=document.page_content,
                metadata=metadata,
            )
        )
        if len(documents) >= top_k:
            break

    return documents


def documents_to_chunks(documents: Sequence[Document]) -> List[Dict[str, object]]:
    chunks: List[Dict[str, object]] = []
    for document in documents:
        metadata = dict(document.metadata)
        distance = float(metadata.pop("distance", 0.0))
        chunks.append(
            {
                "id": str(metadata.get("chunk_id") or document.id or ""),
                "text": document.page_content,
                "metadata": metadata,
                "distance": distance,
            }
        )
    return chunks


def retrieve_chunks(
    question: str,
    categories: Optional[Sequence[str]] = None,
    role_filter: Optional[str] = None,
    top_k: int = 4,
    persist_path: Path | str = DEFAULT_CHROMA_PATH,
) -> List[Dict[str, object]]:
    documents = retrieve_documents(
        question=question,
        categories=categories,
        role_filter=role_filter,
        top_k=top_k,
        persist_path=persist_path,
    )
    return documents_to_chunks(documents)
