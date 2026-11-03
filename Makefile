.PHONY: install lint format typecheck test coverage secret-scan runlog-check eval-gate check run web web-build corpus index ask study demo

install:
	uv sync --all-groups --all-extras
	cd web && npm ci

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	cd web && npm run lint

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

typecheck:
	uv run mypy
	cd web && npm run typecheck

# Unit, integration and e2e tests; offline. Real-model tests need `uv run pytest --live -m live`.
test:
	uv run pytest -q
	cd web && npm test

# Coverage of core/ (floor 80%)
coverage:
	uv run pytest -q --cov=app.core --cov-report=term-missing:skip-covered --cov-fail-under=80

secret-scan:
	uv run dra secret-scan
	git ls-files -z | xargs -0 uv run runlog scan

# The eval regression gate (EVALS.md): re-score the committed studies, run the offline fixture study
eval-gate:
	uv run dra eval-gate

# Every committed experiment log (results/<experiment>/<run_id>/) passes runlog's guarantees
runlog-check:
	uv run runlog validate-all results

# Everything a change must pass, from a fresh clone in a clean shell
check: lint typecheck coverage secret-scan runlog-check eval-gate
	cd web && npm test

# API on http://127.0.0.1:8006 (docs at /docs; serves the built dashboard at / too)
run:
	uv run dra serve

# Dashboard dev server on http://localhost:5106 (needs `make run` in another shell)
web:
	cd web && npm run dev

web-build:
	cd web && npm run build

# Fetch the RBI/SEBI corpus listed in data/sources.yaml (polite: one request every 3 s, < 1 GB)
corpus:
	uv run dra corpus fetch

# Chunk the corpus and build the Qdrant (local mode) and graph indexes
index:
	uv run dra index build

ask:
	uv run dra ask "$(Q)" --mode $(or $(MODE),multi)

# The single- vs multi-agent study. Fake LLM unless DRA_LLM_PROVIDER=openai and DRA_HARD_LIMIT > 0
study:
	uv run dra study run --name $(or $(NAME),fake-full)

# Whole loop with the fake LLM, after `make corpus`: index -> one question -> 10-question study
demo: index
	uv run dra ask "What is the periodicity of updating KYC for high-risk customers?" --mode multi
	uv run dra study run --name demo --limit 10
