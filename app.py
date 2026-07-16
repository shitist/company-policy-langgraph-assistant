from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.build_index import (
    collection_is_ready,
    embedding_model_is_ready,
    get_embedding_model_name,
    initialize_embedding_model,
    rebuild_index,
)
from src.generate import gemini_configured
from src.schemas import RAGRequest, RAGResponse
from src.workflow import delete_policy_thread, run_policy_graph


CATEGORY_LABELS = {
    "ai_tool_policy": "AI Tool Usage Policy",
    "sns_guideline": "SNS Operations Guideline",
    "information_security": "Information Security Policy",
    "copyright_material": "Copyright Material Policy",
    "talent_privacy": "Talent Privacy Protection Policy",
    "fan_content": "Fan Content Usage Policy",
    "expense_policy": "Expense Policy",
    "incident_response": "Public Incident Response Manual",
}

ROLE_LABELS = {
    "all": "All roles / departments",
    "all_staff": "All staff",
    "sns_operator": "SNS operator",
    "content_editor": "Content editor",
    "risk_response": "Risk response",
    "finance_reviewer": "Finance reviewer",
    "security_reviewer": "Security reviewer",
    "talent_support": "Talent support",
}

ANSWER_LANGUAGE_LABELS = {
    "auto": "Auto-detect from question",
    "en": "English",
    "zh": "简体中文",
    "ja": "日本語",
}

SAMPLE_QUESTIONS = [
    "Can I use an AI tool to draft external social media copy?",
    "AIツールでSNS投稿文の下書きを作れますか？",
    "炎上時の初動対応は何ですか？",
    "可以复用粉丝投稿的插画做活动素材吗？",
    "What should an SNS operator check before posting sensitive content?",
    "Can we reuse fan-submitted artwork in a campaign?",
    "What should staff do if a rumor includes private talent information?",
    "What information is required for a reimbursement request?",
    "What is the first response step during a public incident?",
    "Can the company approve my personal vacation request?",
]


def provider_status(provider_choice: str) -> str:
    if provider_choice == "Mock":
        return "Mock mode"
    if gemini_configured() and provider_choice in {"Auto", "Gemini"}:
        return "Gemini configured"
    return "Mock mode"


def metadata_summary(metadata: Dict[str, object]) -> Dict[str, object]:
    keys = [
        "doc_id",
        "category",
        "section_id",
        "role_tags",
        "department_tags",
        "version",
        "effective_date",
        "confidentiality",
        "source_file",
    ]
    return {key: metadata.get(key) for key in keys}


def citation_rows(citations: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows = []
    for chunk in citations:
        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, dict):
            continue
        rows.append(
            {
                "source": metadata.get("doc_title"),
                "section": metadata.get("section_title"),
                "chunk_id": metadata.get("chunk_id", chunk.get("id")),
                "distance": round(float(chunk.get("distance", 0.0)), 4),
            }
        )
    return rows


def trace_text(trace: List[Dict[str, object]]) -> str:
    steps = []
    for event in trace:
        label = str(event.get("node", "unknown"))
        route = str(event.get("route", ""))
        if route:
            label = f"{label} ({route})"
        steps.append(label)
    return " → ".join(steps)


def render_response(response: RAGResponse) -> None:
    if response.get("is_refusal"):
        st.warning(response.get("answer", ""))
    else:
        st.markdown(response.get("answer", ""))

    citations = list(response.get("citations", []))
    st.markdown("**Citation Sources**")
    rows = citation_rows(citations)
    if rows and not response.get("is_refusal"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    elif response.get("is_refusal"):
        st.caption("No citation is shown because the available evidence was insufficient.")
    else:
        st.caption("No valid citation was selected for this answer.")

    metadata = dict(response.get("run_metadata", {}))
    expanded = bool(metadata.get("retrieval_attempt") or metadata.get("generation_attempt"))
    with st.expander("Resolved query and workflow", expanded=expanded):
        st.markdown("**Resolved query**")
        st.code(response.get("standalone_question", ""), language=None)
        st.markdown("**Workflow trace**")
        st.code(trace_text(list(response.get("trace", []))), language=None)
        st.markdown("**Run metadata**")
        st.json(metadata)
        if response.get("error"):
            st.warning(f"Fallback information: {response['error']}")

    chunks = list(response.get("retrieved_chunks", []))
    with st.expander(f"Retrieved source chunks ({len(chunks)})"):
        if not chunks:
            st.caption("No chunks were retrieved. Try removing filters or rebuilding the index.")
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            title = metadata.get("doc_title", "Unknown document")
            section = metadata.get("section_title", "Unknown section")
            chunk_id = metadata.get("chunk_id", chunk.get("id"))
            st.markdown(f"**{index}. {title} / {section} / `{chunk_id}`**")
            st.markdown(str(chunk.get("text", "")))
            st.json(metadata_summary(metadata))
            if index < len(chunks):
                st.divider()


st.set_page_config(page_title="Company Policy RAG Assistant", layout="wide")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex
if "turns" not in st.session_state:
    st.session_state.turns = []

persist_path = Path(os.getenv("CHROMA_DB_PATH", "chroma_db"))
embedding_ready = embedding_model_is_ready()
index_ready = collection_is_ready(persist_path)
rag_ready = embedding_ready and index_ready

with st.sidebar:
    st.header("Conversation")
    st.caption(f"Thread: `{st.session_state.thread_id[:8]}`")
    st.caption("Short-term memory is isolated to this thread and resets when the app restarts.")
    if st.button("New conversation", width="stretch"):
        delete_policy_thread(st.session_state.thread_id)
        st.session_state.thread_id = uuid.uuid4().hex
        st.session_state.turns = []
        st.rerun()

    st.header("Retrieval Settings")
    selected_categories = st.multiselect(
        "Document category",
        options=list(CATEGORY_LABELS.keys()),
        format_func=lambda value: CATEGORY_LABELS.get(value, value),
    )
    selected_role = st.selectbox(
        "Department / role",
        options=list(ROLE_LABELS.keys()),
        format_func=lambda value: ROLE_LABELS.get(value, value),
    )
    top_k = st.slider("Top-k retrieval number", min_value=1, max_value=8, value=4)

    st.header("Generation")
    provider_choice = st.selectbox("Generation provider", options=["Auto", "Mock", "Gemini"])
    response_language = st.selectbox(
        "Answer language",
        options=list(ANSWER_LANGUAGE_LABELS.keys()),
        format_func=lambda value: ANSWER_LANGUAGE_LABELS[value],
    )
    status = provider_status(provider_choice)
    st.metric("Provider status", status)
    if provider_choice == "Gemini" and status != "Gemini configured":
        st.warning("No Gemini API key found. The graph will use mock fallback nodes.")

    st.header("Local RAG Setup")
    st.caption(f"Embedding model: `{get_embedding_model_name()}`")
    st.metric("Embedding cache", "Ready" if embedding_ready else "Not initialized")
    st.metric("Chroma index", "Ready" if index_ready else "Not initialized")

    if not rag_ready:
        st.warning(
            "Local retrieval is not ready. Questions are disabled so model downloads and index builds "
            "cannot start silently during a query."
        )
        if st.button("Initialize local RAG", type="primary", width="stretch"):
            setup = st.status("Initializing local RAG...", expanded=True)
            try:
                if not embedding_ready:
                    setup.write(
                        "Downloading the embedding model explicitly. "
                        "This step has a configurable hard timeout."
                    )
                    initialize_embedding_model()
                    setup.write("Embedding model is available in the local cache.")
                else:
                    setup.write("Using the embedding model already present in the local cache.")

                setup.write("Building the local Chroma index...")
                count = rebuild_index(persist_path=persist_path)
                setup.update(
                    label=f"Local RAG is ready ({count} indexed chunks).",
                    state="complete",
                    expanded=True,
                )
                st.rerun()
            except Exception as exc:
                setup.update(label="Local RAG initialization failed.", state="error", expanded=True)
                st.error(str(exc))

    if st.button("Rebuild Chroma index", width="stretch", disabled=not embedding_ready):
        try:
            with st.spinner("Rebuilding LangChain Chroma index..."):
                count = rebuild_index(persist_path=persist_path)
            st.success(f"Rebuilt V2 index with {count} chunks.")
            st.rerun()
        except Exception as exc:
            st.error(f"Index rebuild failed: {exc}")

st.title("Company Policy RAG Assistant")
st.caption("Hybrid RAG with LangChain components, LangGraph orchestration, citations, and short-term memory")
st.info(
    "The bundled policy documents are fictional and contain no real company data. "
    "Role filters demonstrate retrieval behavior and are not an access-control layer."
)
if not rag_ready:
    st.info("Use **Initialize local RAG** in the sidebar before asking a question.")

for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_response(turn["response"])

st.subheader("Ask a policy question")
sample_question = st.selectbox("Try a sample question", SAMPLE_QUESTIONS)
sample_submitted = st.button("Ask sample", type="secondary", disabled=not rag_ready)
typed_question = st.chat_input(
    "Ask a question or follow up on the current conversation",
    disabled=not rag_ready,
)
question = typed_question or (sample_question if sample_submitted else None)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Running the Hybrid RAG graph..."):
            try:
                response = run_policy_graph(
                    RAGRequest(
                        thread_id=st.session_state.thread_id,
                        question=question,
                        categories=list(selected_categories),
                        role_filter=str(selected_role),
                        top_k=int(top_k),
                        provider_choice=provider_choice.lower(),
                        response_language=response_language,
                        persist_path=persist_path,
                    )
                )
                render_response(response)
                st.session_state.turns.append({"question": question, "response": response})
            except Exception as exc:
                st.error(f"The workflow could not complete ({type(exc).__name__}).")
