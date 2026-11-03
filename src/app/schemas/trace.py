"""One exported OpenTelemetry span, as written to `data/traces/spans.jsonl`."""

from datetime import datetime
from typing import Literal

from app.schemas.corpus import Frozen

AttrValue = str | bool | int | float | list[str] | list[bool] | list[int] | list[float]


class SpanRecord(Frozen):
    trace_id: str  # 32 hex chars
    span_id: str  # 16 hex chars
    parent_id: str | None
    name: str
    start: datetime
    end: datetime
    duration_ms: float
    status: Literal["unset", "ok", "error"]
    attributes: dict[str, AttrValue]
