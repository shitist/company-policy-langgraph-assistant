from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.schemas import RAGRequest
from src.workflow import build_policy_graph, run_policy_graph


EVAL_PATH = Path(__file__).resolve().parents[1] / "eval" / "conversation_questions.jsonl"
CONVERSATIONS = [
    json.loads(line) for line in EVAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()
]


@pytest.mark.parametrize(
    "conversation",
    CONVERSATIONS,
    ids=[conversation["conversation_id"] for conversation in CONVERSATIONS],
)
def test_mock_conversation_eval(conversation: dict, index_path: Path) -> None:
    graph = build_policy_graph()
    thread_id = conversation["conversation_id"]
    previous_answer = None

    for turn in conversation["turns"]:
        result = run_policy_graph(
            RAGRequest(
                thread_id=thread_id,
                question=turn["question"],
                provider_choice="mock",
                persist_path=index_path,
            ),
            graph=graph,
        )
        if turn["expected_behavior"] == "refuse":
            assert result["is_refusal"] is True
            assert result["citations"] == []
        else:
            assert result["is_refusal"] is False
            assert turn["expected_doc_id"] in {
                citation["metadata"]["doc_id"] for citation in result["citations"]
            }
        if turn.get("expected_answer_contains"):
            assert turn["expected_answer_contains"] in result["answer"]
        if turn.get("expected_chunk_id"):
            assert turn["expected_chunk_id"] in {
                citation["metadata"]["chunk_id"] for citation in result["citations"]
            }
        if turn.get("answer_should_change"):
            assert previous_answer is not None
            assert result["answer"] != previous_answer
        previous_answer = result["answer"]
