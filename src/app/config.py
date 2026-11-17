"""Settings, validated at startup. Every value can be set with a `DRA_` env var or in `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

# The owner's Azure AI Foundry deployments (see ENGINEERING.md §6).
AzureModel = Literal["deepseek-v4-pro", "gpt-4o", "gpt-6-luna", "gpt-6.1-sol"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DRA_", env_file=ROOT / ".env", extra="forbid", frozen=True
    )

    data_dir: Path = ROOT / "data"
    results_dir: Path = ROOT / "results"
    database_url: str = f"sqlite:///{ROOT / 'data' / 'dra.db'}"
    host: str = "127.0.0.1"
    port: Annotated[int, Field(gt=0, lt=65536)] = 8006

    # Corpus ingestion: polite, honest, capped.
    sources_file: Path = ROOT / "data" / "sources.yaml"
    corpus_max_bytes: Annotated[int, Field(gt=0)] = 1_000_000_000
    fetch_delay_s: Annotated[float, Field(ge=1.0)] = 3.0
    fetch_timeout_s: Annotated[float, Field(gt=0)] = 60.0
    user_agent: str = "dra-ingester/0.1 (deep-research corpus builder; honours robots.txt)"

    # Retrieval backends. Local implementations are the defaults; the others need the owner's OK.
    embedder: Literal["hash"] = "hash"
    # "hybrid": BM25 and a real embedding model fused, then a cross-encoder re-ranks (the
    # default since 2026-11-17). "v1": BM25 and the hashing embedder, as the 2026-11-03 study ran.
    retrieval: Literal["v1", "hybrid"] = "hybrid"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    # None: fused order without re-ranking.
    reranker_model: str | None = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_candidates: Annotated[int, Field(ge=5, le=200)] = 50
    rerank_top: Annotated[int, Field(ge=5, le=100)] = 30
    # Re-ranked passages scoring below this are dropped, so an agent sees "nothing found" rather
    # than unrelated text. Calibrated 2026-11-17: all 100 study questions' best passage scores
    # >= 0.33; 9 of 10 off-topic probes score below -2 (the highest, -1.73).
    rerank_min_score: float | None = -2.0
    graph_backend: Literal["memory", "neo4j"] = "memory"
    neo4j_uri: str | None = None
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr | None = None
    search_backend: Literal["local"] = "local"

    # LLM access: one OpenAI-compatible client, fake by default, capped by HARD_LIMIT.
    llm_provider: Literal["fake", "openai", "azure"] = "fake"
    llm_base_url: str | None = None
    llm_model: str = "fake"
    llm_api_key: SecretStr | None = None
    judge_model: str | None = None
    hard_limit: Annotated[int, Field(ge=0)] = 0
    llm_timeout_s: Annotated[float, Field(gt=0)] = 120.0
    # 0 makes answers repeatable: the same question gave right and wrong answers in different runs.
    llm_temperature: Annotated[float, Field(ge=0, le=2)] = 0.0
    # Best-effort repeatability: Azure OpenAI reuses the same sampling for the same seed.
    llm_seed: int | None = 7
    # "stepwise": research each planned part in its own loop, in order (agents/stepwise.py)
    single_style: Literal["oneshot", "stepwise", "ensemble"] = "oneshot"
    # "ensemble": K attempts with different seeds, merged (agents/ensemble.py)
    ensemble_k: Annotated[int, Field(ge=2, le=6)] = 3
    ensemble_temperature: Annotated[float, Field(ge=0, le=2)] = 0.7
    ensemble_seed: int = 100
    # Real requests in flight per deployment, at most: a 429 stops a run for good, so queue
    # rather than risk the rate limit (this adds latency, never calls).
    max_inflight: Annotated[int, Field(ge=1, le=64)] = 4
    # USD per 1M tokens, for cost per answer. 0 means "not priced" (fake or self-hosted).
    usd_per_m_input: Annotated[float, Field(ge=0)] = 0.0
    usd_per_m_output: Annotated[float, Field(ge=0)] = 0.0
    # Per-model prices, (input, output) USD per 1M tokens, e.g. {"gpt-4o": [in, out]}.
    model_prices: dict[str, tuple[float, float]] = Field(default_factory=dict)

    # Azure provider: keys come only from this file, as SecretStr (never read them elsewhere).
    azure_env_file: Path = ROOT.parent / ".env.azure"
    azure_lead: AzureModel = "gpt-4o"
    azure_subagent: AzureModel = "gpt-4o"
    azure_single: AzureModel = "gpt-4o"
    azure_citation: AzureModel = "gpt-4o"
    azure_judge: AzureModel = "deepseek-v4-pro"

    # Agents. The same budget applies to the single-agent and the multi-agent arm.
    min_subagents: Annotated[int, Field(ge=1, le=5)] = 3
    max_subagents: Annotated[int, Field(ge=1, le=5)] = 5
    max_rounds: Annotated[int, Field(ge=1, le=3)] = 2
    budget_requests: Annotated[int, Field(gt=0)] = 40
    budget_tool_calls: Annotated[int, Field(gt=0)] = 24
    budget_tokens: Annotated[int, Field(gt=0)] = 150_000
    citation_check: bool = True

    # Experiment logs (runlog, ENGINEERING.md §11) go to `runs_dir`, next to the data dir.
    log_payloads: bool = False

    # Tracing: spans always go to a local JSONL file; Langfuse only when both keys are set.
    # The self-hosted Langfuse in ../00-observability is the default host; its project keys are
    # read from `langfuse_env_file` when given (never copied here or logged).
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_env_file: Path | None = None

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.min_subagents > self.max_subagents:
            raise ValueError("min_subagents must be <= max_subagents")
        if self.llm_provider == "openai" and not self.llm_base_url:
            raise ValueError("DRA_LLM_BASE_URL is required when DRA_LLM_PROVIDER=openai")
        if self.graph_backend == "neo4j" and not self.neo4j_uri:
            raise ValueError("DRA_NEO4J_URI is required when DRA_GRAPH_BACKEND=neo4j")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def runs_dir(self) -> Path:
        """runlog's full raw record per run (git-ignored): `<project>/runs` by default."""
        return self.data_dir.parent / "runs"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "llm_ledger.json"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def trace_path(self) -> Path:
        return self.data_dir / "traces" / "spans.jsonl"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def questions_dir(self) -> Path:
        return self.data_dir / "study" / "questions"

    @property
    def fake(self) -> bool:
        return self.llm_provider == "fake"


@lru_cache
def get_settings() -> Settings:
    return Settings()
