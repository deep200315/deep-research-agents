"""OpenTelemetry tracing: every span goes to a local JSONL file, optionally to memory (tests) and to
Langfuse (only when both Langfuse keys are set).

The file exporter runs synchronously, so a run's spans are on disk by the time the run returns.
It redacts attributes first (runlog's redactor with the Azure keys and hosts as canaries): model
spans carry the endpoint's host in `server.address`, and the API serves this file.
"""

import base64
import json
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, Tracer, format_span_id, format_trace_id
from pydantic import SecretStr
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_settings import BaseSettings, SettingsConfigDict
from runlog.core.redact import Redactor

from app.config import Settings
from app.core.secret_scan import env_secrets
from app.schemas.trace import SpanRecord

MAX_ATTR_CHARS = 8000  # long message dumps are cut in the local file only
_STATUS: dict[StatusCode, Literal["unset", "ok", "error"]] = {
    StatusCode.UNSET: "unset",
    StatusCode.OK: "ok",
    StatusCode.ERROR: "error",
}


def to_record(span: ReadableSpan, redactor: Redactor | None = None) -> SpanRecord:
    ctx = span.get_span_context()
    start = span.start_time or 0
    end = span.end_time or start
    attributes = {
        k: v[:MAX_ATTR_CHARS] if isinstance(v, str) else (list(v) if isinstance(v, tuple) else v)
        for k, v in (span.attributes or {}).items()
    }
    if redactor is not None:
        attributes = redactor.json(attributes)
    return SpanRecord.model_validate(
        {
            "trace_id": format_trace_id(ctx.trace_id) if ctx else "",
            "span_id": format_span_id(ctx.span_id) if ctx else "",
            "parent_id": format_span_id(span.parent.span_id) if span.parent else None,
            "name": span.name,
            "start": datetime.fromtimestamp(start / 1e9, UTC),
            "end": datetime.fromtimestamp(end / 1e9, UTC),
            "duration_ms": (end - start) / 1e6,
            "status": _STATUS[span.status.status_code],
            "attributes": attributes,
        }
    )


class JsonlSpanExporter(SpanExporter):
    """Appends one `SpanRecord` per line."""

    def __init__(self, path: Path, redactor: Redactor) -> None:
        self.path = path
        self.redactor = redactor
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = [to_record(s, self.redactor).model_dump_json() + "\n" for s in spans]
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.writelines(lines)
        return SpanExportResult.SUCCESS


class LangfuseKeys(BaseSettings):
    """The project keys `make env` writes into ../00-observability/.env."""

    model_config = SettingsConfigDict(env_prefix="LANGFUSE_INIT_PROJECT_", extra="ignore")

    public_key: str | None = None
    secret_key: SecretStr | None = None


def langfuse_keys(settings: Settings) -> tuple[str, SecretStr] | None:
    """The settings' own keys, else the ones in `langfuse_env_file`; None unless both exist."""
    public, secret = settings.langfuse_public_key, settings.langfuse_secret_key
    env = settings.langfuse_env_file
    if not (public and secret) and env is not None and env.is_file():
        keys = LangfuseKeys(_env_file=env)
        public, secret = keys.public_key, keys.secret_key
    return (public, secret) if public and secret and secret.get_secret_value() else None


def langfuse_target(settings: Settings) -> tuple[str, dict[str, str]] | None:
    """Langfuse's OTLP/HTTP endpoint and auth header, or None unless both keys are set."""
    keys = langfuse_keys(settings)
    if keys is None:
        return None
    pair = f"{keys[0]}:{keys[1].get_secret_value()}"
    token = base64.b64encode(pair.encode()).decode()
    endpoint = f"{settings.langfuse_host.rstrip('/')}/api/public/otel/v1/traces"
    return endpoint, {"Authorization": f"Basic {token}"}


class Tracing:
    def __init__(self, settings: Settings, *, in_memory: bool = False) -> None:
        self.path = settings.trace_path
        self.provider = TracerProvider(
            resource=Resource.create({"service.name": "deep-research-agents"})
        )
        redactor = Redactor([s.decode() for s in env_secrets(settings.azure_env_file)])
        self.provider.add_span_processor(
            SimpleSpanProcessor(JsonlSpanExporter(self.path, redactor))
        )
        self.memory = InMemorySpanExporter() if in_memory else None
        if self.memory is not None:
            self.provider.add_span_processor(SimpleSpanProcessor(self.memory))
        target = langfuse_target(settings)
        if target is not None:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
            except ImportError as e:  # the optional `langfuse` extra
                raise RuntimeError(
                    "Langfuse keys are set but the exporter is missing: "
                    "install the `langfuse` extra (uv sync --extra langfuse)"
                ) from e
            endpoint, headers = target
            exporter = OTLPSpanExporter(endpoint=endpoint, headers=headers)
            self.provider.add_span_processor(BatchSpanProcessor(exporter))
        self.tracer: Tracer = self.provider.get_tracer("app.research")
        self._instrumentation = InstrumentationSettings(tracer_provider=self.provider)

    def instrumentation(self) -> Instrumentation:
        """The PydanticAI capability that traces agent runs, model requests and tool calls."""
        return Instrumentation(settings=self._instrumentation)

    def spans_for_trace(self, trace_id: str) -> list[SpanRecord]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            records = [
                SpanRecord.model_validate(json.loads(line)) for line in f if trace_id in line
            ]
        return sorted((r for r in records if r.trace_id == trace_id), key=lambda r: r.start)

    def shutdown(self) -> None:
        self.provider.shutdown()
