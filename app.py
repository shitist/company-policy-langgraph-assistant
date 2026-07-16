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
from src.ui_i18n import (
    ANSWER_LANGUAGE_LABELS,
    CATEGORY_LABELS,
    PROVIDER_LABELS,
    ROLE_LABELS,
    SAMPLE_QUESTIONS,
    UI_LANGUAGE_NAMES,
    text as ui_text,
)
from src.workflow import delete_policy_thread, run_policy_graph


def provider_status(provider_choice: str, ui_language: str) -> str:
    if provider_choice == "Mock":
        return ui_text(ui_language, "mock_mode")
    if gemini_configured() and provider_choice in {"Auto", "Gemini"}:
        return ui_text(ui_language, "gemini_configured")
    return ui_text(ui_language, "mock_mode")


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


def citation_rows(citations: List[Dict[str, object]], ui_language: str) -> List[Dict[str, object]]:
    rows = []
    for chunk in citations:
        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, dict):
            continue
        rows.append(
            {
                ui_text(ui_language, "column_source"): metadata.get("doc_title"),
                ui_text(ui_language, "column_section"): metadata.get("section_title"),
                ui_text(ui_language, "column_chunk_id"): metadata.get("chunk_id", chunk.get("id")),
                ui_text(ui_language, "column_distance"): round(float(chunk.get("distance", 0.0)), 4),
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


def render_response(response: RAGResponse, ui_language: str) -> None:
    if response.get("is_refusal"):
        st.warning(response.get("answer", ""))
    else:
        st.markdown(response.get("answer", ""))

    citations = list(response.get("citations", []))
    st.markdown(f"**{ui_text(ui_language, 'citation_sources')}**")
    rows = citation_rows(citations, ui_language)
    if rows and not response.get("is_refusal"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    elif response.get("is_refusal"):
        st.caption(ui_text(ui_language, "no_citation_refusal"))
    else:
        st.caption(ui_text(ui_language, "no_valid_citation"))

    metadata = dict(response.get("run_metadata", {}))
    expanded = bool(metadata.get("retrieval_attempt") or metadata.get("generation_attempt"))
    with st.expander(ui_text(ui_language, "resolved_workflow"), expanded=expanded):
        st.markdown(f"**{ui_text(ui_language, 'resolved_query')}**")
        st.code(response.get("standalone_question", ""), language=None)
        st.markdown(f"**{ui_text(ui_language, 'workflow_trace')}**")
        st.code(trace_text(list(response.get("trace", []))), language=None)
        st.markdown(f"**{ui_text(ui_language, 'run_metadata')}**")
        st.json(metadata)
        if response.get("error"):
            st.warning(ui_text(ui_language, "fallback_information", error=response["error"]))

    chunks = list(response.get("retrieved_chunks", []))
    with st.expander(ui_text(ui_language, "retrieved_chunks", count=len(chunks))):
        if not chunks:
            st.caption(ui_text(ui_language, "no_chunks"))
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            title = metadata.get("doc_title", ui_text(ui_language, "unknown_document"))
            section = metadata.get("section_title", ui_text(ui_language, "unknown_section"))
            chunk_id = metadata.get("chunk_id", chunk.get("id"))
            st.markdown(f"**{index}. {title} / {section} / `{chunk_id}`**")
            st.markdown(str(chunk.get("text", "")))
            st.json(metadata_summary(metadata))
            if index < len(chunks):
                st.divider()


st.set_page_config(page_title="Company Policy RAG Assistant", layout="wide")

st.markdown(
    """
    <style>
    html, body, .stApp, [data-testid="stSidebar"],
    h1, h2, h3, h4, h5, h6, p, label, button,
    input, textarea, select, option, [role="combobox"], [role="option"] {
        font-family: "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei",
                     "Noto Sans SC", "Noto Sans JP", "Yu Gothic UI", Meiryo,
                     Arial, sans-serif !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex
if "turns" not in st.session_state:
    st.session_state.turns = []

ui_language = st.sidebar.selectbox(
    "Interface language",
    options=list(UI_LANGUAGE_NAMES.keys()),
    format_func=lambda value: UI_LANGUAGE_NAMES[value],
    key="ui_language",
)

persist_path = Path(os.getenv("CHROMA_DB_PATH", "chroma_db"))
embedding_ready = embedding_model_is_ready()
index_ready = collection_is_ready(persist_path)
rag_ready = embedding_ready and index_ready

with st.sidebar:
    st.header(ui_text(ui_language, "conversation"))
    st.caption(f"{ui_text(ui_language, 'thread')}: `{st.session_state.thread_id[:8]}`")
    st.caption(ui_text(ui_language, "memory_caption"))
    if st.button(ui_text(ui_language, "new_conversation"), width="stretch"):
        delete_policy_thread(st.session_state.thread_id)
        st.session_state.thread_id = uuid.uuid4().hex
        st.session_state.turns = []
        st.rerun()

    st.header(ui_text(ui_language, "retrieval_settings"))
    selected_categories = st.multiselect(
        ui_text(ui_language, "document_category"),
        options=list(CATEGORY_LABELS[ui_language].keys()),
        format_func=lambda value: CATEGORY_LABELS[ui_language].get(value, value),
    )
    selected_role = st.selectbox(
        ui_text(ui_language, "department_role"),
        options=list(ROLE_LABELS[ui_language].keys()),
        format_func=lambda value: ROLE_LABELS[ui_language].get(value, value),
    )
    top_k = st.slider(ui_text(ui_language, "top_k"), min_value=1, max_value=8, value=4)

    st.header(ui_text(ui_language, "generation"))
    provider_choice = st.selectbox(
        ui_text(ui_language, "generation_provider"),
        options=["Auto", "Mock", "Gemini"],
        format_func=lambda value: PROVIDER_LABELS[ui_language][value],
    )
    response_language = st.selectbox(
        ui_text(ui_language, "answer_language"),
        options=list(ANSWER_LANGUAGE_LABELS[ui_language].keys()),
        format_func=lambda value: ANSWER_LANGUAGE_LABELS[ui_language][value],
    )
    status = provider_status(provider_choice, ui_language)
    st.metric(ui_text(ui_language, "provider_status"), status)
    if provider_choice == "Gemini" and status != ui_text(ui_language, "gemini_configured"):
        st.warning(ui_text(ui_language, "gemini_missing"))

    st.header(ui_text(ui_language, "local_rag_setup"))
    st.caption(f"{ui_text(ui_language, 'embedding_model')}: `{get_embedding_model_name()}`")
    st.metric(
        ui_text(ui_language, "embedding_cache"),
        ui_text(ui_language, "ready" if embedding_ready else "not_initialized"),
    )
    st.metric(
        ui_text(ui_language, "chroma_index"),
        ui_text(ui_language, "ready" if index_ready else "not_initialized"),
    )

    if not rag_ready:
        st.warning(ui_text(ui_language, "rag_not_ready"))
        if st.button(ui_text(ui_language, "initialize_local_rag"), type="primary", width="stretch"):
            setup = st.status(ui_text(ui_language, "initializing_local_rag"), expanded=True)
            try:
                if not embedding_ready:
                    setup.write(ui_text(ui_language, "downloading_embedding"))
                    initialize_embedding_model()
                    setup.write(ui_text(ui_language, "embedding_ready"))
                else:
                    setup.write(ui_text(ui_language, "using_cached_embedding"))

                setup.write(ui_text(ui_language, "building_index"))
                count = rebuild_index(persist_path=persist_path)
                setup.update(
                    label=ui_text(ui_language, "local_rag_ready", count=count),
                    state="complete",
                    expanded=True,
                )
                st.rerun()
            except Exception as exc:
                setup.update(
                    label=ui_text(ui_language, "initialization_failed"),
                    state="error",
                    expanded=True,
                )
                st.error(str(exc))

    if st.button(ui_text(ui_language, "rebuild_index"), width="stretch", disabled=not embedding_ready):
        try:
            with st.spinner(ui_text(ui_language, "rebuilding_index")):
                count = rebuild_index(persist_path=persist_path)
            st.success(ui_text(ui_language, "rebuilt_index", count=count))
            st.rerun()
        except Exception as exc:
            st.error(ui_text(ui_language, "index_rebuild_failed", error=exc))

st.title(ui_text(ui_language, "app_title"))
st.caption(ui_text(ui_language, "app_caption"))
st.info(ui_text(ui_language, "fictional_notice"))
if not rag_ready:
    st.info(ui_text(ui_language, "initialize_hint"))

for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_response(turn["response"], ui_language)

st.subheader(ui_text(ui_language, "ask_policy"))
sample_question = st.selectbox(ui_text(ui_language, "sample_question"), SAMPLE_QUESTIONS[ui_language])
sample_submitted = st.button(
    ui_text(ui_language, "ask_sample"),
    type="secondary",
    disabled=not rag_ready,
)
typed_question = st.chat_input(
    ui_text(ui_language, "chat_placeholder"),
    disabled=not rag_ready,
)
question = typed_question or (sample_question if sample_submitted else None)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner(ui_text(ui_language, "running_graph")):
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
                render_response(response, ui_language)
                st.session_state.turns.append({"question": question, "response": response})
            except Exception as exc:
                st.error(ui_text(ui_language, "workflow_failed", error_type=type(exc).__name__))
