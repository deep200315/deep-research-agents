import os
from collections.abc import Iterator

import pytest

from app.config import Settings


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Tests never read the local `.env` or `DRA_*` variables, so a real key cannot leak in."""
    for name in list(os.environ):
        if name.startswith("DRA_"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    yield
