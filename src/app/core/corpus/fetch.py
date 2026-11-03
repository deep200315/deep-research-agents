"""A polite, honest fetcher: our own user agent, robots.txt, one request per host every few
seconds, size caps. Bot-protection pages are recorded as failures and never worked around."""

import re
import time
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from pydantic import BaseModel, ConfigDict

from app.config import Settings
from app.schemas.corpus import SiteTerms

MAX_RESPONSE_BYTES = 60_000_000
MAX_REDIRECTS = 5
BOT_PROTECTION = "bot protection; not bypassed"

# F5 (TSPD/bobcmn) and Cloudflare challenge scripts. Captcha and "access denied" pages are matched
# on their <title> only: a document may say "unauthorised access" in its text, and every SEBI page
# carries a captcha login form.
_BLOCK_MARKERS = re.compile(rb"TSPD|bobcmn|cf-chl|cf_chl_opt|challenge-platform")
_BLOCK_TITLE = re.compile(
    rb"<title[^>]*>[^<]*(unauthori[sz]ed access|access denied|request rejected|just a moment"
    rb"|attention required|captcha)",
    re.IGNORECASE,
)


class FetchError(Exception):
    """A fetch we gave up on. The message is the reason recorded in `failures.jsonl`."""


class Fetched(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    content_type: str
    body: bytes

    @property
    def is_pdf(self) -> bool:
        return self.content_type == "application/pdf" or self.body.startswith(b"%PDF")


def is_bot_protection(body: bytes) -> bool:
    if body.startswith(b"%PDF"):
        return False
    head = body[:65536]
    return bool(_BLOCK_MARKERS.search(head) or _BLOCK_TITLE.search(head))


class Fetcher:
    """One client for a whole ingest run. `budget_bytes` is what is left of the corpus cap."""

    def __init__(
        self,
        settings: Settings,
        sites: list[SiteTerms],
        *,
        budget_bytes: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            headers={"User-Agent": settings.user_agent},
            timeout=settings.fetch_timeout_s,
            transport=transport,
        )
        self._agent = settings.user_agent
        self._delay = settings.fetch_delay_s
        self._sites = {s.host: s for s in sites}
        self._last: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser | bool] = {}
        self.budget_bytes = budget_bytes

    def close(self) -> None:
        self._client.close()

    def get(self, url: str) -> Fetched:
        """Fetch one document, following redirects through the same robots and delay checks."""
        for _ in range(MAX_REDIRECTS + 1):
            if not self._allowed(url):
                raise FetchError("disallowed by robots.txt")
            limit = min(MAX_RESPONSE_BYTES, self.budget_bytes)
            status, headers, body = self._request(url, limit=limit)
            if status in (301, 302, 303, 307, 308) and "location" in headers:
                url = urljoin(url, headers["location"])
                continue
            if is_bot_protection(body):
                raise FetchError(BOT_PROTECTION)
            if status != 200:
                raise FetchError(f"HTTP {status}")
            if not body:
                raise FetchError("empty response")
            self.budget_bytes -= len(body)
            content_type = headers.get("content-type", "").split(";")[0].strip().lower()
            return Fetched(content_type=content_type, body=body)
        raise FetchError("too many redirects")

    def _request(
        self, url: str, *, limit: int, follow: bool = False
    ) -> tuple[int, httpx.Headers, bytes]:
        """GET with the per-host delay and the size cap; one retry on a dropped connection."""
        for attempt in (1, 2):
            self._wait(urlsplit(url).netloc)
            try:
                with self._client.stream("GET", url, follow_redirects=follow) as response:
                    declared = int(response.headers.get("content-length") or 0)
                    if declared > limit:
                        raise FetchError(_too_big(limit))
                    body = bytearray()
                    for part in response.iter_bytes():
                        body += part
                        if len(body) > limit:
                            raise FetchError(_too_big(limit))
                    return response.status_code, response.headers, bytes(body)
            except httpx.TransportError as e:
                if attempt == 2:
                    raise FetchError(f"network error: {type(e).__name__}") from e
        raise AssertionError("unreachable")

    def _wait(self, host: str) -> None:
        last = self._last.get(host)
        if last is not None:
            remaining = last + self._delay - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
        self._last[host] = time.monotonic()

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        host = parts.netloc
        if host not in self._robots:
            self._robots[host] = self._load_robots(f"{parts.scheme}://{host}/robots.txt", host)
        rules = self._robots[host]
        return rules if isinstance(rules, bool) else rules.can_fetch(self._agent, url)

    def _load_robots(self, robots_url: str, host: str) -> RobotFileParser | bool:
        """RFC 9309: 4xx means no rules; 5xx or unreachable means keep out. A block page instead
        of robots.txt is not guessed at: the site's reviewed terms in sources.yaml decide."""
        try:
            status, _, body = self._request(robots_url, limit=1_000_000, follow=True)
        except FetchError:
            return False
        if is_bot_protection(body):
            site = self._sites.get(host)
            return site is not None and site.robots in ("allowed", "not_served")
        if 400 <= status < 500:
            return True
        if status != 200:
            return False
        parser = RobotFileParser(robots_url)
        parser.parse(body.decode("utf-8", errors="replace").splitlines())
        return parser


def _too_big(limit: int) -> str:
    if limit < MAX_RESPONSE_BYTES:
        return "corpus size cap reached"
    return f"response larger than {MAX_RESPONSE_BYTES // 1_000_000} MB"
