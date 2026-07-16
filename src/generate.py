from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence

from langchain_google_genai import ChatGoogleGenerativeAI

from src.mock_responses import generate_mock_answer
from src.prompts import build_grounded_prompt, get_refusal_text, normalize_response_language


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_environment() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except Exception:
        return


def gemini_configured() -> bool:
    load_environment()
    return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))


def get_gemini_model(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    load_environment()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Gemini API key is not configured")
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        api_key=api_key,
        temperature=temperature,
        timeout=30,
        max_retries=1,
    )


def message_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, Sequence):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content or "").strip()


def cited_chunk_ids(text: str, chunks: List[Dict[str, object]]) -> List[str]:
    known_ids = []
    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        chunk_id = str(metadata.get("chunk_id") or chunk.get("id") or "")
        if chunk_id:
            known_ids.append(chunk_id)
    return [chunk_id for chunk_id in known_ids if f"[{chunk_id}]" in text]


def safe_provider_error(exc: Exception, operation: str = "generation") -> str:
    return f"Gemini {operation} failed ({type(exc).__name__}); mock fallback was used."


def generate_with_gemini(
    question: str,
    chunks: List[Dict[str, object]],
    response_language: str | None = "auto",
    strict_grounding: bool = False,
    current_question: str | None = None,
) -> Dict[str, object]:
    language = normalize_response_language(response_language, question)
    refusal_text = get_refusal_text(language)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if not gemini_configured():
        return generate_mock_answer(
            question,
            chunks,
            response_language=language,
            current_question=current_question,
        )

    try:
        model = get_gemini_model(temperature=0.2)
        response = model.invoke(
            build_grounded_prompt(
                question,
                chunks,
                response_language=language,
                strict_grounding=strict_grounding,
            )
        )
        text = message_text(response.content)
    except Exception as exc:
        fallback = generate_mock_answer(
            question,
            chunks,
            response_language=language,
            current_question=current_question,
        )
        fallback["provider"] = "mock-fallback"
        fallback["error"] = safe_provider_error(exc)
        return fallback

    if not text:
        text = refusal_text

    return {
        "answer": text,
        "provider": "gemini",
        "model": model_name,
        "language": language,
        "used_chunk_ids": cited_chunk_ids(text, chunks),
        "is_refusal": text.strip() == refusal_text,
    }


def generate_answer(
    question: str,
    chunks: List[Dict[str, object]],
    provider_choice: str = "auto",
    response_language: str | None = "auto",
    strict_grounding: bool = False,
    current_question: str | None = None,
) -> Dict[str, object]:
    load_environment()
    provider_choice = provider_choice.lower()
    language = normalize_response_language(response_language, question)
    refusal_text = get_refusal_text(language)

    if not chunks:
        return {
            "answer": refusal_text,
            "provider": "mock",
            "language": language,
            "used_chunk_ids": [],
            "is_refusal": True,
        }

    if provider_choice == "mock":
        return generate_mock_answer(
            question,
            chunks,
            response_language=language,
            current_question=current_question,
        )

    if provider_choice == "gemini":
        if gemini_configured():
            return generate_with_gemini(
                question,
                chunks,
                response_language=language,
                strict_grounding=strict_grounding,
                current_question=current_question,
            )
        fallback = generate_mock_answer(
            question,
            chunks,
            response_language=language,
            current_question=current_question,
        )
        fallback["provider"] = "mock-no-api-key"
        return fallback

    if gemini_configured():
        return generate_with_gemini(
            question,
            chunks,
            response_language=language,
            strict_grounding=strict_grounding,
            current_question=current_question,
        )

    return generate_mock_answer(
        question,
        chunks,
        response_language=language,
        current_question=current_question,
    )
