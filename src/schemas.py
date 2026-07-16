from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from src.build_index import DEFAULT_CHROMA_PATH


ProviderChoice = Literal["auto", "mock", "gemini"]
ResponseLanguage = Literal["auto", "en", "zh", "ja"]


class TraceEvent(TypedDict, total=False):
    node: str
    status: str
    route: str
    retrieval_attempt: int
    generation_attempt: int
    detail: str


class RAGState(TypedDict, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    original_question: str
    standalone_question: str
    last_standalone_question: str
    categories: List[str]
    role_filter: str
    top_k: int
    provider_choice: ProviderChoice
    response_language: ResponseLanguage
    persist_path: str
    retrieved_documents: List[Document]
    retrieval_attempt: int
    evidence_status: Literal["not_checked", "sufficient", "insufficient"]
    evidence_reason: str
    generation_attempt: int
    validation_status: Literal["not_checked", "valid", "invalid"]
    answer: str
    used_chunk_ids: List[str]
    is_refusal: bool
    provider: str
    model: str
    language: str
    current_topic: str | None
    last_topic: str | None
    retrieval_error: bool
    trace: List[TraceEvent]
    error: str | None


@dataclass(frozen=True)
class RAGRequest:
    thread_id: str
    question: str
    categories: List[str] = field(default_factory=list)
    role_filter: str = "all"
    top_k: int = 4
    provider_choice: ProviderChoice = "auto"
    response_language: ResponseLanguage = "auto"
    persist_path: Path | str = DEFAULT_CHROMA_PATH


class RAGResponse(TypedDict):
    answer: str
    is_refusal: bool
    citations: List[Dict[str, object]]
    retrieved_chunks: List[Dict[str, object]]
    standalone_question: str
    run_metadata: Dict[str, Any]
    trace: List[TraceEvent]
    error: str | None
