import os
import socket
from collections.abc import Iterator
from typing import Any

import pytest

from app.config import Settings

LEVELS = ("unit", "integration", "e2e", "live", "gpu")
LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class NetworkBlockedError(RuntimeError):
    pass


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="run `live` tests (real model calls)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Every test carries exactly one level marker; `live` tests run only with --live."""
    unlabelled = [
        item.nodeid
        for item in items
        if sum(1 for level in LEVELS if item.get_closest_marker(level)) != 1
    ]
    if unlabelled:
        raise pytest.UsageError(f"tests need exactly one of {LEVELS}: {unlabelled[:5]}")
    if not config.getoption("--live"):
        skip = pytest.mark.skip(reason="real model calls: run with --live")
        for item in items:
            if item.get_closest_marker("live"):
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Tests never read the local `.env`, `DRA_*` or `AZURE_*` variables: no real key leaks in."""
    for name in list(os.environ):
        if name.startswith(("DRA_", "AZURE_")):
            monkeypatch.delenv(name)
    # The offline v1 search: the hybrid search's models are a download (its own tests use
    # stand-in embedders and re-rankers instead).
    monkeypatch.setenv("DRA_RETRIEVAL", "v1")
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    yield


@pytest.fixture(autouse=True)
def _no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every non-live test is offline: only loopback addresses and Unix sockets are reachable."""
    if request.node.get_closest_marker("live"):
        return
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def check(sock: socket.socket, address: Any) -> None:
        if sock.family != socket.AF_UNIX and address[0] not in LOCAL_HOSTS:
            raise NetworkBlockedError(f"network access in a non-live test: {address[0]}")

    def connect(sock: socket.socket, address: Any) -> None:
        check(sock, address)
        real_connect(sock, address)

    def connect_ex(sock: socket.socket, address: Any) -> int:
        check(sock, address)
        return real_connect_ex(sock, address)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in LOCAL_HOSTS and host is not None:
            raise NetworkBlockedError(f"name lookup in a non-live test: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
