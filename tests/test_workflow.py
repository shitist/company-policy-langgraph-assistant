from __future__ import annotations

from pathlib import Path

import pytest

from src.mock_responses import detect_topic
from src.schemas import RAGRequest
from src.workflow import build_policy_graph, delete_policy_thread, run_policy_graph


def ask(graph, index_path: Path, thread_id: str, question: str):
    return run_policy_graph(
        RAGRequest(
            thread_id=thread_id,
            question=question,
            provider_choice="mock",
            persist_path=index_path,
        ),
        graph=graph,
    )


def test_graph_exposes_the_bounded_hybrid_nodes() -> None:
    graph = build_policy_graph()
    nodes = set(graph.get_graph().nodes)
    assert {
        "contextualize_question",
        "retrieve_documents",
        "grade_evidence",
        "rewrite_query",
        "generate_answer",
        "validate_answer",
        "regenerate_answer",
        "refuse",
    }.issubset(nodes)


@pytest.mark.parametrize(
    "question",
    [
        "Can I use an AI tool to draft external social media copy?",
        "可以使用 AI 工具起草对外发布的 SNS 文案吗？",
        "AI ツールで外部向け SNS 投稿文の下書きを作れますか？",
    ],
)
def test_ai_social_copy_sample_has_the_same_topic_in_all_ui_languages(question: str) -> None:
    assert detect_topic(question) == "ai_tool_policy"


@pytest.mark.parametrize("categories", [[], ["ai_tool_policy"]])
def test_chinese_ai_social_copy_sample_is_answered(
    categories: list[str], index_path: Path
) -> None:
    graph = build_policy_graph()
    result = run_policy_graph(
        RAGRequest(
            thread_id=f"chinese-ai-social-copy-{len(categories)}",
            question="可以使用 AI 工具起草对外发布的 SNS 文案吗？",
            categories=categories,
            provider_choice="mock",
            persist_path=index_path,
        ),
        graph=graph,
    )

    assert result["is_refusal"] is False
    assert result["run_metadata"]["evidence_status"] == "sufficient"
    assert {citation["metadata"]["category"] for citation in result["citations"]} == {
        "ai_tool_policy"
    }


def test_same_thread_resolves_a_follow_up(index_path: Path) -> None:
    graph = build_policy_graph()
    first = ask(
        graph,
        index_path,
        "expense-thread",
        "What information is required for a reimbursement request?",
    )
    follow_up = ask(graph, index_path, "expense-thread", "What if it is missing?")

    assert first["is_refusal"] is False
    assert follow_up["is_refusal"] is False
    assert "expense_policy" in follow_up["standalone_question"]
    assert {citation["metadata"]["doc_id"] for citation in follow_up["citations"]} == {
        "expense_policy"
    }
    assert any(event.get("route") == "follow_up" for event in follow_up["trace"])


def test_new_thread_does_not_inherit_context(index_path: Path) -> None:
    graph = build_policy_graph()
    ask(
        graph,
        index_path,
        "source-thread",
        "What information is required for a reimbursement request?",
    )
    isolated = ask(graph, index_path, "isolated-thread", "What if it is missing?")

    assert isolated["is_refusal"] is True
    assert isolated["run_metadata"]["retrieval_attempt"] == 1
    assert "expense_policy" not in isolated["standalone_question"]


def test_out_of_scope_question_rewrites_once_then_refuses(index_path: Path) -> None:
    result = ask(
        build_policy_graph(),
        index_path,
        "scope-thread",
        "How many paid vacation days does this company provide?",
    )

    assert result["is_refusal"] is True
    assert result["citations"] == []
    assert result["run_metadata"]["retrieval_attempt"] == 1
    assert [event["node"] for event in result["trace"]].count("rewrite_query") == 1


def test_self_contained_out_of_scope_question_does_not_reuse_previous_topic(index_path: Path) -> None:
    graph = build_policy_graph()
    ask(
        graph,
        index_path,
        "scope-conversation",
        "What information is required for a reimbursement request?",
    )
    result = ask(
        graph,
        index_path,
        "scope-conversation",
        "How many paid vacation days does this company provide?",
    )

    assert result["is_refusal"] is True
    assert "expense_policy" not in result["standalone_question"]
    assert not any(event.get("route") == "follow_up" for event in result["trace"])


def test_category_filter_does_not_turn_an_out_of_scope_question_into_an_answer(index_path: Path) -> None:
    result = run_policy_graph(
        RAGRequest(
            thread_id="filtered-scope-thread",
            question="How many paid vacation days does this company provide?",
            categories=["expense_policy"],
            provider_choice="mock",
            persist_path=index_path,
        ),
        graph=build_policy_graph(),
    )

    assert result["is_refusal"] is True
    assert result["citations"] == []


def test_explicit_new_topic_in_same_thread_starts_a_standalone_turn(index_path: Path) -> None:
    graph = build_policy_graph()
    ask(
        graph,
        index_path,
        "topic-switch-thread",
        "What information is required for a reimbursement request?",
    )
    result = ask(
        graph,
        index_path,
        "topic-switch-thread",
        "What should an SNS operator check before posting sensitive content?",
    )

    assert result["is_refusal"] is False
    assert "expense_policy" not in result["standalone_question"]
    assert any(event.get("route") == "standalone" for event in result["trace"])
    assert {citation["metadata"]["doc_id"] for citation in result["citations"]} == {
        "sns_guideline"
    }


def test_deleted_default_thread_does_not_retain_follow_up_context(index_path: Path) -> None:
    thread_id = "deleted-default-thread"
    run_policy_graph(
        RAGRequest(
            thread_id=thread_id,
            question="What information is required for a reimbursement request?",
            provider_choice="mock",
            persist_path=index_path,
        )
    )
    delete_policy_thread(thread_id)
    result = run_policy_graph(
        RAGRequest(
            thread_id=thread_id,
            question="What if it is missing?",
            provider_choice="mock",
            persist_path=index_path,
        )
    )

    assert result["is_refusal"] is True


def test_citations_are_from_the_current_retrieval(index_path: Path) -> None:
    result = ask(
        build_policy_graph(),
        index_path,
        "citation-thread",
        "Can we reuse fan-submitted artwork in a campaign?",
    )
    retrieved_ids = {chunk["metadata"]["chunk_id"] for chunk in result["retrieved_chunks"]}
    citation_ids = {chunk["metadata"]["chunk_id"] for chunk in result["citations"]}

    assert result["is_refusal"] is False
    assert citation_ids
    assert citation_ids.issubset(retrieved_ids)
    assert result["run_metadata"]["generation_attempt"] <= 1


def test_mock_fan_permission_follow_up_changes_the_policy_answer(index_path: Path) -> None:
    graph = build_policy_graph()
    first = ask(
        graph,
        index_path,
        "fan-permission-thread",
        "可以使用粉丝的投稿制作活动KV图吗？",
    )
    follow_up = ask(graph, index_path, "fan-permission-thread", "那如果获得了粉丝许可呢？")

    citation_ids = {chunk["metadata"]["chunk_id"] for chunk in follow_up["citations"]}
    assert first["is_refusal"] is False
    assert follow_up["is_refusal"] is False
    assert follow_up["answer"] != first["answer"]
    assert "本次活动/KV 的具体用途" in follow_up["answer"]
    assert "fan_content_policy::permission-record::chunk_001" in citation_ids
    assert any(event.get("route") == "follow_up" for event in follow_up["trace"])
