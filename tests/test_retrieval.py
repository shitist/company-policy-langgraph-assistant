from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.retrieve import retrieve_chunks


EVAL_PATH = Path(__file__).resolve().parents[1] / "eval" / "policy_questions.jsonl"
CASES = [json.loads(line) for line in EVAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("case", CASES, ids=[case["question_id"] for case in CASES])
def test_expected_document_is_retrieved(case: dict, index_path: Path) -> None:
    chunks = retrieve_chunks(
        question=case["question"],
        categories=case["category_filter"],
        role_filter=case["role_filter"],
        top_k=4,
        persist_path=index_path,
    )
    retrieved_doc_ids = {chunk["metadata"].get("doc_id") for chunk in chunks}
    if case["expected_behavior"] == "answer":
        assert retrieved_doc_ids.intersection(case["expected_doc_ids"])


def test_role_filter_is_applied(index_path: Path) -> None:
    chunks = retrieve_chunks(
        question="fan submitted artwork permission",
        role_filter="finance_reviewer",
        top_k=8,
        persist_path=index_path,
    )
    for chunk in chunks:
        tags = f"{chunk['metadata'].get('role_tags', '')},{chunk['metadata'].get('department_tags', '')}"
        assert "finance_reviewer" in tags or "all_staff" in tags
