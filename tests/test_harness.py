"""The test harness itself: offline by default, loopback allowed."""

import socket

import pytest

from tests.conftest import NetworkBlockedError

pytestmark = pytest.mark.unit


def test_internet_is_blocked() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("example.com", 443), timeout=1)
    with pytest.raises(NetworkBlockedError):
        socket.socket().connect(("93.184.215.14", 443))


def test_loopback_is_allowed() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=1):
            pass
