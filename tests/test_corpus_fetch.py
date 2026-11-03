"""The fetcher: honest user agent, robots.txt, one request per host per delay, size caps, and
bot-protection pages recorded as failures instead of worked around."""

from collections.abc import Iterator

import httpx
import pytest

from app.config import Settings
from app.core.corpus import fetch
from app.core.corpus.fetch import BOT_PROTECTION, Fetcher, FetchError, is_bot_protection
from app.schemas.corpus import SiteTerms

pytestmark = pytest.mark.unit

# Shapes of real block pages: F5's challenge, and what www.rbi.org.in serves for robots.txt.
F5_PAGE = (
    b'<!DOCTYPE html><html><head><script src="/TSPD/08c70ea5e1ab?type=7"></script></head>'
    b"<body><script>window.bobcmn = 1;</script><noscript>Please enable JavaScript</noscript>"
    b"</body></html>"
)
UNAUTHORISED = (
    b"<html><head><title>Unauthorised Access </title></head><body><center><p>"
    b"You are not authorized to view this page. Please contact concerned Support Team."
    b"</center></body></html>"
)
PAGE = b"<html><body><p>Master Direction text.</p></body></html>"
ALLOW_MOST = b"User-agent: *\nDisallow: /private/\n"

Route = tuple[int, bytes] | tuple[int, bytes, dict[str, str]]


class FakeTime:
    """Stands in for the `time` module: sleeping advances the clock, nothing really waits."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeTime]:
    fake = FakeTime()
    monkeypatch.setattr(fetch, "time", fake)
    yield fake


def transport(routes: dict[str, Route], seen: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        route = routes.get(str(request.url))
        if route is None:
            return httpx.Response(404, content=b"not found")
        status, body, *rest = route
        return httpx.Response(status, content=body, headers=rest[0] if rest else None)

    return httpx.MockTransport(handler)


def make_fetcher(
    routes: dict[str, Route],
    *,
    sites: list[SiteTerms] | None = None,
    budget: int = 10**9,
) -> tuple[Fetcher, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    fetcher = Fetcher(
        Settings(), sites or [], budget_bytes=budget, transport=transport(routes, seen)
    )
    return fetcher, seen


def test_honest_user_agent_and_one_request_per_host_per_delay(clock: FakeTime) -> None:
    fetcher, seen = make_fetcher(
        {
            "https://a.test/robots.txt": (200, ALLOW_MOST),
            "https://a.test/one.html": (200, PAGE, {"content-type": "text/html; charset=utf-8"}),
            "https://a.test/two.pdf": (200, b"%PDF-1.4 ...", {"content-type": "application/pdf"}),
            "https://b.test/robots.txt": (404, b""),
            "https://b.test/three.html": (200, PAGE),
        }
    )
    one = fetcher.get("https://a.test/one.html")
    two = fetcher.get("https://a.test/two.pdf")
    fetcher.get("https://b.test/three.html")

    assert (one.content_type, one.is_pdf, two.is_pdf) == ("text/html", False, True)
    assert {r.headers["user-agent"] for r in seen} == {Settings().user_agent}
    assert all("cookie" not in r.headers for r in seen)
    # Five requests to two hosts: each host's first request goes at once, every later one waits.
    assert clock.sleeps == [3.0, 3.0, 3.0]


def test_robots_disallow_is_obeyed_without_requesting_the_page(clock: FakeTime) -> None:
    fetcher, seen = make_fetcher({"https://a.test/robots.txt": (200, ALLOW_MOST)})
    with pytest.raises(FetchError, match=r"disallowed by robots\.txt"):
        fetcher.get("https://a.test/private/doc.html")
    assert [str(r.url) for r in seen] == ["https://a.test/robots.txt"]


@pytest.mark.parametrize(
    ("robots", "allowed"),
    [((404, b""), True), ((403, b""), True), ((500, b""), False), ((503, b""), False)],
)
def test_robots_status_follows_rfc_9309(clock: FakeTime, robots: Route, allowed: bool) -> None:
    fetcher, _ = make_fetcher(
        {"https://a.test/robots.txt": robots, "https://a.test/doc.html": (200, PAGE)}
    )
    if allowed:
        assert fetcher.get("https://a.test/doc.html").body == PAGE
    else:
        with pytest.raises(FetchError, match="robots"):
            fetcher.get("https://a.test/doc.html")


def test_unreachable_robots_means_keep_out(clock: FakeTime) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    fetcher = Fetcher(Settings(), [], budget_bytes=10**9, transport=httpx.MockTransport(handler))
    with pytest.raises(FetchError, match="robots"):
        fetcher.get("https://a.test/doc.html")


@pytest.mark.parametrize(
    ("robots", "allowed"), [("not_served", True), ("disallowed", False), (None, False)]
)
def test_blocked_robots_txt_defers_to_the_reviewed_site_terms(
    clock: FakeTime, robots: str | None, allowed: bool
) -> None:
    sites = (
        [SiteTerms.model_validate({"host": "www.rbi.test", "robots": robots, "notes": "checked"})]
        if robots
        else []
    )
    fetcher, _ = make_fetcher(
        {
            "https://www.rbi.test/robots.txt": (418, UNAUTHORISED),
            "https://www.rbi.test/doc.aspx?id=1": (200, PAGE),
        },
        sites=sites,
    )
    if allowed:
        assert fetcher.get("https://www.rbi.test/doc.aspx?id=1").body == PAGE
    else:
        with pytest.raises(FetchError, match=r"disallowed by robots\.txt"):
            fetcher.get("https://www.rbi.test/doc.aspx?id=1")


def test_bot_protection_is_recorded_not_bypassed(clock: FakeTime) -> None:
    fetcher, seen = make_fetcher(
        {"https://docs.test/robots.txt": (200, F5_PAGE), "https://docs.test/a.pdf": (200, F5_PAGE)},
        sites=[SiteTerms(host="docs.test", robots="not_served", notes="reviewed")],
    )
    with pytest.raises(FetchError) as caught:
        fetcher.get("https://docs.test/a.pdf")
    assert str(caught.value) == BOT_PROTECTION
    # One try, same honest client: no second user agent, no cookies, no retry.
    assert [str(r.url) for r in seen] == ["https://docs.test/robots.txt", "https://docs.test/a.pdf"]
    assert {r.headers["user-agent"] for r in seen} == {Settings().user_agent}


def test_redirects_go_through_the_target_hosts_robots(clock: FakeTime) -> None:
    fetcher, seen = make_fetcher(
        {
            "https://a.test/robots.txt": (404, b""),
            "https://a.test/old": (302, b"", {"location": "https://b.test/new"}),
            "https://b.test/robots.txt": (200, b"User-agent: *\nDisallow: /\n"),
        }
    )
    with pytest.raises(FetchError, match=r"disallowed by robots\.txt"):
        fetcher.get("https://a.test/old")
    assert "https://b.test/new" not in [str(r.url) for r in seen]


def test_size_caps(clock: FakeTime) -> None:
    routes: dict[str, Route] = {
        "https://a.test/robots.txt": (404, b""),
        "https://a.test/huge.pdf": (200, b"%PDF", {"content-length": "70000000"}),
        "https://a.test/doc.html": (200, PAGE),
    }
    fetcher, _ = make_fetcher(routes)
    with pytest.raises(FetchError, match="larger than 60 MB"):
        fetcher.get("https://a.test/huge.pdf")

    fetcher, _ = make_fetcher(routes, budget=len(PAGE) + 5)
    fetcher.get("https://a.test/doc.html")
    assert fetcher.budget_bytes == 5
    with pytest.raises(FetchError, match="corpus size cap reached"):
        fetcher.get("https://a.test/doc.html")


def test_one_retry_after_a_dropped_connection(clock: FakeTime) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        calls += 1
        if calls == 1:
            raise httpx.RemoteProtocolError("peer closed connection", request=request)
        return httpx.Response(200, content=PAGE)

    fetcher = Fetcher(Settings(), [], budget_bytes=10**9, transport=httpx.MockTransport(handler))
    assert fetcher.get("https://a.test/doc.html").body == PAGE
    assert calls == 2


def test_block_page_detection() -> None:
    cloudflare = b"<html><head><title>Just a moment...</title></head><body></body></html>"
    sebi_page = (
        b"<html><head><title>SEBI | Master Circular for Stock Brokers</title></head><body>"
        b'<form id="login"><div class="h-captcha" data-sitekey="x"></div>'
        b'<script src="https://hcaptcha.com/1/api.js"></script></form>'
        b"<p>Stock brokers shall prevent unauthorised access to client accounts.</p></body></html>"
    )
    assert is_bot_protection(F5_PAGE)
    assert is_bot_protection(UNAUTHORISED)
    assert is_bot_protection(cloudflare)
    assert not is_bot_protection(sebi_page)
    assert not is_bot_protection(b"%PDF-1.7 TSPD bobcmn")
    assert not is_bot_protection(PAGE)
