from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_chat_shell_renders() -> None:
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "Company Policy RAG Assistant"
    assert app.chat_input[0].placeholder == "Ask a question or follow up on the current conversation"
    assert any(button.label == "New conversation" for button in app.button)
    assert any(selectbox.label == "Generation provider" for selectbox in app.selectbox)
