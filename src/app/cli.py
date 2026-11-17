"""Command line: corpus, index, ask, study, serve. Calls core/ only."""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from runlog import Tokens

from app.config import ROOT, get_settings
from app.core.backfill import backfill_smoke, backfill_study
from app.core.corpus.ingest import ingest, rechunk
from app.core.corpus.store import CorpusStore
from app.core.evals.gate import Thresholds, gate
from app.core.evals.scorecard import table as scorecard_table
from app.core.llm.azure import AzureConfigError
from app.core.llm.budget import BudgetExceededError, CallBudget, ProviderStoppedError
from app.core.llm.models import ModelFactory, Role
from app.core.llm.smoke import logged_smoke
from app.core.retrieval.index import build_indexes
from app.core.run_store import RunStore
from app.core.secret_scan import env_secrets, files_to_scan, scan
from app.core.services import build_services
from app.core.study.importer import import_study
from app.core.study.questions import check_questions, dependency_counts, load_questions
from app.core.study_service import stops_study
from app.db.session import Database
from app.schemas.research import Budget, Mode, ResearchResult
from app.schemas.study import StudyRunConfig

# Never print local variables in tracebacks: a real client holds an API key.
app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_show_locals=False)
corpus_app = typer.Typer(no_args_is_help=True, help="Fetch and inspect the RBI/SEBI corpus.")
index_app = typer.Typer(no_args_is_help=True, help="Build the retrieval indexes.")
study_app = typer.Typer(no_args_is_help=True, help="The single- vs multi-agent study.")
app.add_typer(corpus_app, name="corpus")
app.add_typer(index_app, name="index")
app.add_typer(study_app, name="study")


@corpus_app.command("fetch")
def corpus_fetch(
    refresh: Annotated[bool, typer.Option(help="Fetch documents again even if present.")] = False,
    only: Annotated[list[str] | None, typer.Option(help="Only these doc ids.")] = None,
) -> None:
    """Fetch every source in data/sources.yaml (polite, honest, capped at 1 GB)."""
    report = ingest(get_settings(), refresh=refresh, only=only)
    typer.echo(report.model_dump_json(indent=2))


@corpus_app.command("rechunk")
def corpus_rechunk() -> None:
    """Re-split the extracted texts into chunks."""
    typer.echo(f"{rechunk(get_settings())} chunks")


@corpus_app.command("stats")
def corpus_stats() -> None:
    typer.echo(CorpusStore(get_settings().corpus_dir).stats().model_dump_json(indent=2))


@index_app.command("build")
def index_build() -> None:
    """Build the entity/citation graph (and check the vector index builds)."""
    settings = get_settings()
    stats = build_indexes(settings, CorpusStore(settings.corpus_dir))
    typer.echo(stats.model_dump_json(indent=2))


@app.command()
def ask(
    question: str,
    mode: Annotated[Mode, typer.Option(help="multi or single")] = Mode.MULTI,
    as_json: Annotated[bool, typer.Option("--json", help="Print the full result as JSON.")] = False,
) -> None:
    """Answer one question and print the cited answer."""
    services = build_services(get_settings())
    result = asyncio.run(services.ask.ask(question, mode))
    typer.echo(result.model_dump_json(indent=2) if as_json else _render(result))


def _render(result: ResearchResult) -> str:
    lines = [f"[{result.mode.value}] {result.question}", ""]
    if result.fake:
        lines += ["(fake LLM: this answer tests the pipeline, it is not a model's answer)", ""]
    lines += [result.answer or "(no supported claims)", ""]
    for n, chunk_id in enumerate(result.cited_chunk_ids, 1):
        citation = next(
            c for claim in result.claims for c in claim.citations if c.chunk_id == chunk_id
        )
        lines.append(f"[{n}] {citation.title} ({chunk_id}) {citation.url}")
    dropped = [c for c in result.checks if c.verdict == "unsupported"]
    u = result.usage
    lines += [
        "",
        f"claims kept {len(result.claims)}/{len(result.draft_claims)}, dropped {len(dropped)}; "
        f"tokens {u.total_tokens} (in {u.input_tokens}, out {u.output_tokens}); "
        f"requests {u.requests}; tool calls {u.tool_calls}; {result.latency_s:.2f} s; "
        f"${u.cost_usd:.4f}; run {result.run_id}",
    ]
    if result.error:
        lines.append(f"error: {result.error}")
    return "\n".join(lines)


@study_app.command("check")
def study_check() -> None:
    """Check the question set against the corpus (ids, passages, facts)."""
    settings = get_settings()
    questions = load_questions(settings.questions_dir)
    problems = check_questions(questions, CorpusStore(settings.corpus_dir))
    counts = {d.value: n for d, n in dependency_counts(questions).items()}
    typer.echo(f"{len(questions)} questions {counts}")
    for problem in problems:
        typer.echo(f"  {problem}")
    if problems:
        raise typer.Exit(1)


@study_app.command("run")
def study_run(
    name: Annotated[str, typer.Option(help="A name for this run.")] = "study",
    limit: Annotated[int | None, typer.Option(help="Only this many questions.")] = None,
    question_id: Annotated[
        list[str] | None, typer.Option("--question-id", help="Only these question ids.")
    ] = None,
    mode: Annotated[list[Mode] | None, typer.Option(help="Arms to run (default both).")] = None,
    concurrency: Annotated[int, typer.Option(min=1, max=16)] = 4,
) -> None:
    """Run both arms on the questions, score them and write the report."""
    settings = get_settings()
    services = build_services(settings)
    config = StudyRunConfig(
        name=name,
        modes=mode or [Mode.SINGLE, Mode.MULTI],
        question_ids=question_id,
        limit=limit,
        concurrency=concurrency,
        budget=Budget(
            max_requests=settings.budget_requests,
            max_tool_calls=settings.budget_tool_calls,
            max_tokens=settings.budget_tokens,
        ),
    )
    report = asyncio.run(
        services.study.run(
            config,
            fake=services.models.fake,
            model=services.models.model_name(Role.LEAD),
            judge_model=services.models.model_name(Role.JUDGE),
        )
    )
    out = settings.results_dir / "study" / report.run_id
    typer.echo(f"study {report.run_id}: {report.questions} questions -> {out / 'report.md'}")
    for c in report.comparisons:
        typer.echo(
            f"  {c.slice:<11} n={c.n:<3} multi-single accuracy {c.accuracy_delta:+.2f} "
            f"[{c.accuracy_delta_ci.low:+.2f}, {c.accuracy_delta_ci.high:+.2f}]  "
            f"wins {c.multi_wins}/{c.single_wins}  tokens x{_ratio(c.token_ratio)}"
        )


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


@app.command("smoke")
def smoke_cmd(
    role: Annotated[Role, typer.Option(help="Whose deployment to check.")] = Role.LEAD,
) -> None:
    """Spend exactly one real call to check the endpoint (needs DRA_HARD_LIMIT above calls used)."""
    settings = get_settings()
    models = ModelFactory(settings, CallBudget(settings.hard_limit, settings.ledger_path))
    typer.echo(asyncio.run(logged_smoke(models, role)).model_dump_json(indent=2))


@study_app.command("import")
def study_import(run_dir: Path) -> None:
    """Load a study run written elsewhere (e.g. results/gpu/study/<run_id>) into the database."""
    settings = get_settings()
    run_id = import_study(RunStore(Database(settings.database_url)), run_dir)
    typer.echo(f"imported study {run_id}")


backfill_app = typer.Typer(no_args_is_help=True, help="Backfill runs made before runlog.")
app.add_typer(backfill_app, name="backfill")


def _tokens(spec: str) -> tuple[str, Tokens]:
    role, counts = spec.split("=")
    given, produced = counts.split("/")
    return role, Tokens(input=int(given), output=int(produced))


@backfill_app.command("smoke")
def backfill_smoke_cmd(
    tokens: Annotated[list[str], typer.Option(help="role=input/output, as `dra smoke` printed")],
    reply: Annotated[list[str], typer.Option(help="role=reply, as `dra smoke` printed")],
) -> None:
    """Log the smoke calls on the ledger as a runlog run (no model is called)."""
    settings = get_settings()
    ledger = CallBudget(settings.hard_limit, settings.ledger_path).ledger()
    models = ModelFactory(
        settings.model_copy(update={"llm_provider": "azure"}), CallBudget(0, settings.ledger_path)
    )
    roles = {e.purpose for e in ledger.entries}
    run_dir = backfill_smoke(
        settings,
        ledger,
        deployments={r: models.endpoint(Role(r)).deployment for r in roles},
        tokens=dict(_tokens(t) for t in tokens),
        replies={r.split("=", 1)[0]: r.split("=", 1)[1] for r in reply},
    )
    typer.echo(run_dir)


@backfill_app.command("study")
def backfill_study_cmd(
    results_dir: Path,
    ledger_calls: Annotated[int, typer.Option(help="The ledger count while the study ran.")],
) -> None:
    """Log a fake study run from its results files and the trace file (no model is called)."""
    settings = get_settings()
    typer.echo(backfill_study(settings, results_dir, settings.trace_path, ledger_calls))


@app.command("eval-gate")
def eval_gate(
    thresholds: Annotated[Path, typer.Option(help="The gate's bounds.")] = ROOT
    / "evals"
    / "thresholds.yaml",
    write_expected: Annotated[
        bool, typer.Option(help="Rewrite the fixture study's expected report first.")
    ] = False,
) -> None:
    """Re-score the committed studies and run the offline fixture study; fail on any bound."""
    checks = gate(Thresholds.load(thresholds), write_expected=write_expected)
    for check in checks:
        typer.echo(f"{'ok  ' if check.ok else 'FAIL'} {check.name}: {check.detail}")
    failed = sum(1 for c in checks if not c.ok)
    typer.echo(f"eval gate: {len(checks) - failed} passed, {failed} failed")
    if failed:
        raise typer.Exit(1)


@app.command("retrieval-eval")
def retrieval_eval() -> None:
    """The free search test: each search method against the study's gold passages (no calls)."""
    from app.core.evals.retrieval import run_retrieval_eval

    typer.echo(f"logged to {run_retrieval_eval(get_settings())}")


@app.command("retrieval-scorecard")
def retrieval_scorecard(run: str) -> None:
    """The search-test table for EVALS.md, from results/retrieval/<run>."""
    from app.core.evals.retrieval import retrieval_table

    typer.echo(retrieval_table(ROOT / "results" / "retrieval" / run))


@app.command("eval-scorecard")
def eval_scorecard(
    run_id: Annotated[str, typer.Argument()] = "3eb86321-4c31-4204-8bd2-ccfcbb97dc1f",
) -> None:
    """Print EVALS.md's results table, generated from a committed study."""
    typer.echo(scorecard_table(run_id))


@app.command("secret-scan")
def secret_scan() -> None:
    """Fail if a key, endpoint URL or host appears in tracked files, logs, results or the DB."""
    settings = get_settings()
    extra = [ROOT / "results", ROOT / "runs", settings.data_dir / "traces"]
    extra += [settings.ledger_path, settings.data_dir / "dra.db"]
    findings = scan(files_to_scan(ROOT, extra), env_secrets(settings.azure_env_file), ROOT)
    for finding in findings:
        typer.echo(f"{finding.kind}: {finding.path}", err=True)
    typer.echo(f"secret scan: {len(findings)} finding(s)")
    if findings:
        raise typer.Exit(1)


@app.command()
def budget() -> None:
    """Show the real-call ledger (HARD_LIMIT, calls used, stop reason)."""
    settings = get_settings()
    typer.echo(CallBudget(settings.hard_limit, settings.ledger_path).status().model_dump_json())


@app.command()
def serve(
    host: Annotated[str | None, typer.Option()] = None,
    port: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Serve the API (and the built dashboard) on 127.0.0.1:8006."""
    settings = get_settings()
    uvicorn.run(
        "app.main:create_app", factory=True, host=host or settings.host, port=port or settings.port
    )


def main() -> None:
    """Entry point. A budget or provider stop ends the command with one plain line."""
    try:
        app()
    except AzureConfigError as error:
        typer.echo(f"stopped: {error}", err=True)
        raise SystemExit(2) from None
    except Exception as error:
        if not stops_study(error):
            raise
        seen: BaseException | None = error
        while seen is not None and not isinstance(seen, BudgetExceededError | ProviderStoppedError):
            seen = seen.__cause__ or seen.__context__
        typer.echo(f"stopped: {seen}", err=True)
        raise SystemExit(2) from None
