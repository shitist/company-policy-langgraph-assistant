from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Dict, List, Literal, Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.generate import gemini_configured, generate_answer, get_gemini_model
from src.mock_responses import TOPIC_KEYWORDS, detect_topic
from src.prompts import (
    CONTEXTUALIZE_PROMPT,
    EVIDENCE_GRADE_PROMPT,
    GROUNDING_GRADE_PROMPT,
    QUERY_REWRITE_PROMPT,
    format_context,
    get_refusal_text,
    normalize_response_language,
)
from src.retrieve import documents_to_chunks, retrieve_documents
from src.schemas import RAGRequest, RAGResponse, RAGState, TraceEvent


class StandaloneQuestion(BaseModel):
    standalone_question: str = Field(description="A complete standalone query for policy retrieval")


class EvidenceGrade(BaseModel):
    verdict: Literal["sufficient", "insufficient"]
    reason: str = Field(description="A short non-chain-of-thought reason label")


class QueryRewrite(BaseModel):
    rewritten_query: str = Field(description="A single improved policy retrieval query")


class GroundingGrade(BaseModel):
    verdict: Literal["supported", "unsupported"]
    reason: str = Field(description="A short non-chain-of-thought reason label")


FOLLOW_UP_MARKERS = (
    "that",
    "then",
    "what if",
    "how about",
    "and if",
    "it",
    "those",
    "那",
    "那么",
    "如果",
    "这个",
    "这种",
    "それ",
    "では",
    "もし",
    "その場合",
)

DEFAULT_CHECKPOINTER = InMemorySaver()


def _trace(
    state: RAGState,
    node: str,
    status: str = "ok",
    route: str = "",
    detail: str = "",
) -> List[TraceEvent]:
    event: TraceEvent = {
        "node": node,
        "status": status,
        "retrieval_attempt": int(state.get("retrieval_attempt", 0)),
        "generation_attempt": int(state.get("generation_attempt", 0)),
    }
    if route:
        event["route"] = route
    if detail:
        event["detail"] = detail
    return [*state.get("trace", []), event]


def _safe_error(exc: Exception, operation: str) -> str:
    return f"{operation} failed ({type(exc).__name__})."


def _merge_error(existing: str | None, new_error: str | None) -> str | None:
    if not new_error:
        return existing
    if not existing:
        return new_error
    if new_error in existing:
        return existing
    return f"{existing} {new_error}"


def _use_gemini(state: RAGState) -> bool:
    return state.get("provider_choice", "auto") != "mock" and gemini_configured()


def _message_text(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return str(content)


def _history_text(messages: Sequence[AnyMessage]) -> str:
    lines = []
    for message in list(messages)[-6:]:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        lines.append(f"{role}: {_message_text(message)}")
    return "\n".join(lines) or "No previous messages."


def _needs_context(question: str, last_question: str | None) -> bool:
    if not last_question:
        return False
    lowered = question.lower().strip()
    short_question = len(question.split()) <= 6 or len(question) <= 18
    marker_match = False
    for marker in FOLLOW_UP_MARKERS:
        if marker.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(marker)}(?![a-z0-9])", lowered):
                marker_match = True
                break
        elif marker in lowered:
            marker_match = True
            break
    return marker_match or (short_question and detect_topic(question) is None)


def _topic_from_state(state: RAGState, question: str) -> str | None:
    return detect_topic(question)


def _mock_contextualize(state: RAGState, question: str, needs_context: bool) -> tuple[str, str | None]:
    previous = state.get("last_standalone_question", "")
    topic = _topic_from_state(state, question)
    if needs_context and not topic:
        topic = state.get("last_topic")
    standalone = question if not needs_context else f"{previous}\nFollow-up question: {question}".strip()
    if topic and topic not in standalone:
        standalone = f"{standalone}\nPolicy topic: {topic}"
    return standalone, topic


def prepare_input(state: RAGState) -> Dict[str, object]:
    question = str(state.get("original_question", "")).strip()
    if not question:
        raise ValueError("Question must not be empty")
    top_k = min(max(int(state.get("top_k", 4)), 1), 8)
    provider = str(state.get("provider_choice", "auto")).lower()
    if provider not in {"auto", "mock", "gemini"}:
        provider = "auto"
    language = str(state.get("response_language", "auto")).lower()
    if language not in {"auto", "en", "zh", "ja"}:
        language = "auto"
    return {
        "original_question": question,
        "categories": [value for value in state.get("categories", []) if value],
        "role_filter": str(state.get("role_filter", "all") or "all"),
        "top_k": top_k,
        "provider_choice": provider,
        "response_language": language,
        "retrieved_documents": [],
        "retrieval_attempt": 0,
        "evidence_status": "not_checked",
        "evidence_reason": "",
        "generation_attempt": 0,
        "validation_status": "not_checked",
        "answer": "",
        "used_chunk_ids": [],
        "is_refusal": False,
        "provider": "",
        "model": "",
        "language": normalize_response_language(language, question),
        "current_topic": None,
        "retrieval_error": False,
        "trace": [
            {
                "node": "prepare_input",
                "status": "ok",
                "retrieval_attempt": 0,
                "generation_attempt": 0,
            }
        ],
        "error": None,
    }


def contextualize_question(state: RAGState) -> Dict[str, object]:
    question = state["original_question"]
    needs_context = _needs_context(question, state.get("last_standalone_question"))
    standalone, topic = _mock_contextualize(state, question, needs_context)
    error: str | None = None

    if needs_context and _use_gemini(state):
        try:
            messages = list(state.get("messages", []))
            history = messages[:-1] if messages and isinstance(messages[-1], HumanMessage) else messages
            result = get_gemini_model(temperature=0).with_structured_output(StandaloneQuestion).invoke(
                CONTEXTUALIZE_PROMPT.invoke(
                    {"history": _history_text(history[-6:]), "question": question}
                )
            )
            candidate = result.standalone_question.strip()
            if candidate:
                standalone = candidate
                topic = _topic_from_state(state, standalone)
                if not topic and needs_context:
                    topic = state.get("last_topic")
        except Exception as exc:
            error = _safe_error(exc, "Contextualization")

    route = "follow_up" if needs_context else "standalone"
    return {
        "standalone_question": standalone,
        "current_topic": topic,
        "trace": _trace(state, "contextualize_question", route=route),
        "error": _merge_error(state.get("error"), error),
    }


def retrieve_documents_node(state: RAGState) -> Dict[str, object]:
    try:
        documents = retrieve_documents(
            question=state["standalone_question"],
            categories=state.get("categories", []),
            role_filter=state.get("role_filter", "all"),
            top_k=state.get("top_k", 4),
            persist_path=state.get("persist_path", "chroma_db"),
        )
        return {
            "retrieved_documents": documents,
            "retrieval_error": False,
            "trace": _trace(state, "retrieve_documents", detail=f"retrieved={len(documents)}"),
        }
    except Exception as exc:
        error = _safe_error(exc, "Retrieval")
        return {
            "retrieved_documents": [],
            "retrieval_error": True,
            "error": _merge_error(state.get("error"), error),
            "trace": _trace(state, "retrieve_documents", status="error", route="refuse"),
        }


def _heuristic_evidence_grade(state: RAGState) -> tuple[str, str]:
    documents = state.get("retrieved_documents", [])
    if not documents:
        return "insufficient", "no_documents"
    topic = state.get("current_topic") or detect_topic(state.get("standalone_question", ""))
    if not topic:
        return "insufficient", "unrecognized_topic"
    categories = {str(document.metadata.get("category", "")) for document in documents}
    if topic in categories:
        return "sufficient", "topic_and_metadata_match"
    return "insufficient", "topic_metadata_mismatch"


def grade_evidence(state: RAGState) -> Dict[str, object]:
    if state.get("retrieval_error"):
        verdict, reason = "insufficient", "retrieval_error"
    else:
        verdict, reason = _heuristic_evidence_grade(state)

    error: str | None = None
    if state.get("retrieved_documents") and _use_gemini(state):
        try:
            chunks = documents_to_chunks(state["retrieved_documents"])
            result = get_gemini_model(temperature=0).with_structured_output(EvidenceGrade).invoke(
                EVIDENCE_GRADE_PROMPT.invoke(
                    {"question": state["standalone_question"], "context": format_context(chunks)}
                )
            )
            verdict, reason = result.verdict, result.reason[:120]
        except Exception as exc:
            error = _safe_error(exc, "Evidence grading")

    return {
        "evidence_status": verdict,
        "evidence_reason": reason,
        "trace": _trace(state, "grade_evidence", route=verdict, detail=reason),
        "error": _merge_error(state.get("error"), error),
    }


def route_after_evidence(state: RAGState) -> str:
    if state.get("evidence_status") == "sufficient":
        return "generate_answer"
    if state.get("retrieval_error"):
        return "refuse"
    if int(state.get("retrieval_attempt", 0)) < 1:
        return "rewrite_query"
    return "refuse"


def _mock_rewrite(state: RAGState) -> str:
    topic = state.get("current_topic") or _topic_from_state(state, state["standalone_question"])
    if not topic:
        return f"{state['standalone_question']} company policy evidence"
    keywords = " ".join(TOPIC_KEYWORDS.get(topic, [])[:6])
    return f"{state['standalone_question']}\nRetrieval terms: {keywords}"


def rewrite_query(state: RAGState) -> Dict[str, object]:
    rewritten = _mock_rewrite(state)
    error: str | None = None
    if _use_gemini(state):
        try:
            headings = "\n".join(
                f"- {doc.metadata.get('doc_title')} / {doc.metadata.get('section_title')}"
                for doc in state.get("retrieved_documents", [])
            ) or "No documents retrieved."
            result = get_gemini_model(temperature=0).with_structured_output(QueryRewrite).invoke(
                QUERY_REWRITE_PROMPT.invoke(
                    {
                        "original_question": state["original_question"],
                        "question": state["standalone_question"],
                        "headings": headings,
                    }
                )
            )
            candidate = result.rewritten_query.strip()
            if candidate:
                rewritten = candidate
        except Exception as exc:
            error = _safe_error(exc, "Query rewrite")

    next_attempt = int(state.get("retrieval_attempt", 0)) + 1
    state_for_trace: RAGState = {**state, "retrieval_attempt": next_attempt}
    return {
        "standalone_question": rewritten,
        "retrieval_attempt": next_attempt,
        "trace": _trace(state_for_trace, "rewrite_query", route="retry_retrieval"),
        "error": _merge_error(state.get("error"), error),
    }


def _run_generation(state: RAGState, strict_grounding: bool) -> Dict[str, object]:
    result = generate_answer(
        question=state["standalone_question"],
        current_question=state["original_question"],
        chunks=documents_to_chunks(state.get("retrieved_documents", [])),
        provider_choice=state.get("provider_choice", "auto"),
        response_language=state.get("response_language", "auto"),
        strict_grounding=strict_grounding,
    )
    node = "regenerate_answer" if strict_grounding else "generate_answer"
    return {
        "answer": str(result.get("answer", "")),
        "provider": str(result.get("provider", "mock")),
        "model": str(result.get("model", "mock")),
        "language": str(result.get("language", "en")),
        "used_chunk_ids": [str(value) for value in result.get("used_chunk_ids", [])],
        "is_refusal": bool(result.get("is_refusal", False)),
        "validation_status": "not_checked",
        "trace": _trace(state, node),
        "error": _merge_error(state.get("error"), str(result.get("error") or "") or None),
    }


def generate_answer_node(state: RAGState) -> Dict[str, object]:
    return _run_generation(state, strict_grounding=False)


def regenerate_answer(state: RAGState) -> Dict[str, object]:
    next_attempt = int(state.get("generation_attempt", 0)) + 1
    state_for_generation: RAGState = {**state, "generation_attempt": next_attempt}
    result = _run_generation(state_for_generation, strict_grounding=True)
    result["generation_attempt"] = next_attempt
    return result


def _structural_validation(state: RAGState) -> tuple[bool, str]:
    if state.get("is_refusal"):
        return False, "generator_refused"
    answer = state.get("answer", "").strip()
    used_ids = state.get("used_chunk_ids", [])
    known_ids = {
        str(document.metadata.get("chunk_id") or document.id or "")
        for document in state.get("retrieved_documents", [])
    }
    if not answer:
        return False, "empty_answer"
    if not used_ids:
        return False, "missing_citations"
    if not set(used_ids).issubset(known_ids):
        return False, "unknown_citation"
    if not all(f"[{chunk_id}]" in answer for chunk_id in used_ids):
        return False, "citation_not_in_answer"
    topic = state.get("current_topic")
    if state.get("provider", "").startswith("mock") and topic:
        categories = {str(doc.metadata.get("category", "")) for doc in state.get("retrieved_documents", [])}
        if topic not in categories:
            return False, "mock_topic_mismatch"
    return True, "citation_integrity_passed"


def validate_answer(state: RAGState) -> Dict[str, object]:
    valid, reason = _structural_validation(state)
    error: str | None = None
    if valid and state.get("provider") == "gemini" and gemini_configured():
        try:
            chunks = documents_to_chunks(state.get("retrieved_documents", []))
            result = get_gemini_model(temperature=0).with_structured_output(GroundingGrade).invoke(
                GROUNDING_GRADE_PROMPT.invoke(
                    {
                        "question": state["standalone_question"],
                        "answer": state["answer"],
                        "context": format_context(chunks),
                    }
                )
            )
            valid = result.verdict == "supported"
            reason = result.reason[:120]
        except Exception as exc:
            error = _safe_error(exc, "Grounding validation")

    verdict = "valid" if valid else "invalid"
    return {
        "validation_status": verdict,
        "trace": _trace(state, "validate_answer", route=verdict, detail=reason),
        "error": _merge_error(state.get("error"), error),
    }


def route_after_validation(state: RAGState) -> str:
    if state.get("validation_status") == "valid":
        return "finalize_response"
    if int(state.get("generation_attempt", 0)) < 1 and not state.get("retrieval_error"):
        return "regenerate_answer"
    return "refuse"


def finalize_response(state: RAGState) -> Dict[str, object]:
    answer = state.get("answer", "")
    return {
        "messages": [AIMessage(content=answer)],
        "last_standalone_question": state.get("standalone_question", state.get("original_question", "")),
        "last_topic": state.get("current_topic"),
        "trace": _trace(state, "finalize_response", route="complete"),
    }


def refuse(state: RAGState) -> Dict[str, object]:
    language = normalize_response_language(
        state.get("response_language", "auto"),
        state.get("original_question", ""),
    )
    answer = get_refusal_text(language)
    reason = state.get("evidence_reason") or "invalid_grounding"
    provider = state.get("provider") or ("gemini" if _use_gemini(state) else "mock")
    model = state.get("model") or (
        os.getenv("GEMINI_MODEL", "gemini-2.5-flash") if provider == "gemini" else "mock"
    )
    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
        "is_refusal": True,
        "used_chunk_ids": [],
        "provider": provider,
        "model": str(model),
        "language": language,
        "last_standalone_question": state.get("standalone_question", state.get("original_question", "")),
        "last_topic": state.get("current_topic"),
        "trace": _trace(state, "refuse", route="end", detail=reason),
    }


def build_policy_graph(checkpointer: InMemorySaver | None = None):
    builder = StateGraph(RAGState)
    builder.add_node("prepare_input", prepare_input)
    builder.add_node("contextualize_question", contextualize_question)
    builder.add_node("retrieve_documents", retrieve_documents_node)
    builder.add_node("grade_evidence", grade_evidence)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("generate_answer", generate_answer_node)
    builder.add_node("validate_answer", validate_answer)
    builder.add_node("regenerate_answer", regenerate_answer)
    builder.add_node("finalize_response", finalize_response)
    builder.add_node("refuse", refuse)

    builder.add_edge(START, "prepare_input")
    builder.add_edge("prepare_input", "contextualize_question")
    builder.add_edge("contextualize_question", "retrieve_documents")
    builder.add_edge("retrieve_documents", "grade_evidence")
    builder.add_conditional_edges(
        "grade_evidence",
        route_after_evidence,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "refuse": "refuse",
        },
    )
    builder.add_edge("rewrite_query", "retrieve_documents")
    builder.add_edge("generate_answer", "validate_answer")
    builder.add_conditional_edges(
        "validate_answer",
        route_after_validation,
        {
            "finalize_response": "finalize_response",
            "regenerate_answer": "regenerate_answer",
            "refuse": "refuse",
        },
    )
    builder.add_edge("regenerate_answer", "validate_answer")
    builder.add_edge("finalize_response", END)
    builder.add_edge("refuse", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


@lru_cache(maxsize=1)
def get_policy_graph():
    return build_policy_graph(checkpointer=DEFAULT_CHECKPOINTER)


def delete_policy_thread(thread_id: str) -> None:
    if thread_id:
        DEFAULT_CHECKPOINTER.delete_thread(thread_id)


def run_policy_graph(request: RAGRequest, graph=None) -> RAGResponse:
    compiled_graph = graph or get_policy_graph()
    state = compiled_graph.invoke(
        {
            "messages": [HumanMessage(content=request.question.strip())],
            "original_question": request.question,
            "categories": request.categories,
            "role_filter": request.role_filter,
            "top_k": request.top_k,
            "provider_choice": request.provider_choice,
            "response_language": request.response_language,
            "persist_path": str(request.persist_path),
        },
        config={"configurable": {"thread_id": request.thread_id}},
    )
    chunks = documents_to_chunks(state.get("retrieved_documents", []))
    used_ids = set(state.get("used_chunk_ids", []))
    citations = [
        chunk
        for chunk in chunks
        if str(chunk.get("metadata", {}).get("chunk_id") or chunk.get("id")) in used_ids
    ]
    return {
        "answer": str(state.get("answer", "")),
        "is_refusal": bool(state.get("is_refusal", False)),
        "citations": citations,
        "retrieved_chunks": chunks,
        "standalone_question": str(state.get("standalone_question", request.question)),
        "run_metadata": {
            "provider": state.get("provider", "mock"),
            "model": state.get("model", "mock"),
            "answer_language": state.get("language", "en"),
            "top_k": state.get("top_k", request.top_k),
            "categories": state.get("categories", []) or "all",
            "role_filter": state.get("role_filter", "all"),
            "retrieved_chunks": len(chunks),
            "retrieval_attempt": state.get("retrieval_attempt", 0),
            "generation_attempt": state.get("generation_attempt", 0),
            "evidence_status": state.get("evidence_status", "not_checked"),
        },
        "trace": list(state.get("trace", [])),
        "error": state.get("error"),
    }
