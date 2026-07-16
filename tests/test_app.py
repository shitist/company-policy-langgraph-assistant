from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_chat_shell_renders() -> None:
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)

    assert not app.exception
    assert app.sidebar.selectbox[0].label == "Interface language / 界面语言 / 表示言語"
    assert app.title[0].value == "Company Policy RAG Assistant"
    assert app.chat_input[0].placeholder == "Ask a question or follow up on the current conversation"
    assert any(button.label == "New conversation" for button in app.sidebar.button)
    assert any(selectbox.label == "Generation provider" for selectbox in app.sidebar.selectbox)


@pytest.mark.parametrize(
    ("language_option", "title", "chat_placeholder", "new_conversation"),
    [
        (
            "English",
            "Company Policy RAG Assistant",
            "Ask a question or follow up on the current conversation",
            "New conversation",
        ),
        ("简体中文", "企业政策 RAG 助手", "输入问题，或在当前对话中继续追问", "新建对话"),
        ("日本語", "社内ポリシー RAG アシスタント", "質問を入力するか、現在の会話で続けて質問してください", "新しい会話"),
    ],
)
def test_ui_language_switches_all_primary_labels(
    language_option: str,
    title: str,
    chat_placeholder: str,
    new_conversation: str,
) -> None:
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    app.sidebar.selectbox[0].select(language_option).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == title
    assert app.chat_input[0].placeholder == chat_placeholder
    assert any(button.label == new_conversation for button in app.sidebar.button)
