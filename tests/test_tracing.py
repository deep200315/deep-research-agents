import base64
import json
import sys
from pathlib import Path

import pytest

from app.config import Settings
from app.core.tracing import MAX_ATTR_CHARS, Tracing, langfuse_target
from app.schemas.trace import SpanRecord
from tests.test_agents_fixtures import make_settings

pytestmark = pytest.mark.integration


def test_spans_land_in_the_jsonl_file_and_in_memory(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    tracing = Tracing(settings, in_memory=True)
    with (
        tracing.tracer.start_as_current_span("outer", attributes={"run_id": "r1"}) as outer,
        tracing.tracer.start_as_current_span("inner") as inner,
    ):
        inner.set_attribute("long", "x" * (MAX_ATTR_CHARS + 50))
        inner.set_attribute("ids", ["a", "b"])
    with tracing.tracer.start_as_current_span("other"):
        pass

    lines = settings.trace_path.read_text().splitlines()
    records = [SpanRecord.model_validate(json.loads(line)) for line in lines]
    assert [r.name for r in records] == ["inner", "outer", "other"]
    trace_id = format(outer.get_span_context().trace_id, "032x")
    found = tracing.spans_for_trace(trace_id)
    assert [r.name for r in found] == ["outer", "inner"]
    assert found[1].parent_id == found[0].span_id and found[0].parent_id is None
    assert len(str(found[1].attributes["long"])) == MAX_ATTR_CHARS
    assert found[1].attributes["ids"] == ["a", "b"]
    assert found[0].status == "unset" and found[0].duration_ms >= 0
    assert tracing.memory is not None and len(tracing.memory.get_finished_spans()) == 3
    assert tracing.spans_for_trace("0" * 32) == []


def test_langfuse_only_with_both_keys(tmp_path: Path) -> None:
    assert langfuse_target(make_settings(tmp_path)) is None
    assert langfuse_target(make_settings(tmp_path, langfuse_public_key="pk-lf-1")) is None
    settings = make_settings(
        tmp_path,
        langfuse_public_key="pk-lf-1",
        langfuse_secret_key="sk-lf-2",
        langfuse_host="https://lf.example.test/",
    )
    target = langfuse_target(settings)
    assert target is not None
    endpoint, headers = target
    assert endpoint == "https://lf.example.test/api/public/otel/v1/traces"
    assert headers["Authorization"] == "Basic " + base64.b64encode(b"pk-lf-1:sk-lf-2").decode()
    Tracing(settings).shutdown()  # builds the exporter; nothing was traced, so nothing is sent


def test_langfuse_keys_come_from_the_observability_env_file(tmp_path: Path) -> None:
    env = tmp_path / "observability.env"
    env.write_text(
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-file\nLANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-file\n"
    )
    target = langfuse_target(make_settings(tmp_path, langfuse_env_file=env))
    assert target is not None
    endpoint, headers = target
    assert endpoint == "http://localhost:3000/api/public/otel/v1/traces"  # self-hosted default
    assert (
        headers["Authorization"] == "Basic " + base64.b64encode(b"pk-lf-file:sk-lf-file").decode()
    )
    own = make_settings(
        tmp_path, langfuse_env_file=env, langfuse_public_key="pk-a", langfuse_secret_key="sk-b"
    )
    own_target = langfuse_target(own)
    assert own_target is not None
    assert own_target[1]["Authorization"].endswith(base64.b64encode(b"pk-a:sk-b").decode())
    assert langfuse_target(make_settings(tmp_path, langfuse_env_file=tmp_path / "none")) is None


def test_langfuse_keys_without_the_extra_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.http.trace_exporter", None)
    settings = make_settings(tmp_path, langfuse_public_key="pk", langfuse_secret_key="sk")
    with pytest.raises(RuntimeError, match="langfuse"):
        Tracing(settings)


def test_trace_file_never_holds_endpoint_hosts_or_keys(tmp_path: Path) -> None:
    host = "my-res." + "example-cloud.net"
    key = "e" * 40
    env = tmp_path / ".env.azure"
    env.write_text(f"AZURE_GPT4O_BASE_URL=https://{host}/openai/v1\nAZURE_GPT4O_API_KEY={key}\n")
    tracing = Tracing(Settings(data_dir=tmp_path, azure_env_file=env))
    with tracing.tracer.start_as_current_span("chat gpt-4o") as span:
        span.set_attribute("server.address", host)
        span.set_attribute("gen_ai.input.messages", f"calling https://{host}/x with {key}")
    tracing.shutdown()
    stored = tracing.path.read_text()
    assert host not in stored
    assert key not in stored
    assert "chat gpt-4o" in stored
