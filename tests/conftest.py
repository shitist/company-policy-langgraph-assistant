from __future__ import annotations

from pathlib import Path

import pytest

from src.build_index import rebuild_index


@pytest.fixture(scope="session")
def index_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("chroma-v2")
    assert rebuild_index(persist_path=path) == 49
    return path
