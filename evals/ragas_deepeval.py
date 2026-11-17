"""RAGAS and DeepEval metrics over a finished study run, judged by the study's judge model.

Every judge request goes through the project's budgeted client, so `DRA_HARD_LIMIT` caps the real
calls in code and each one is written to the shared ledger. Run:

  DRA_LLM_PROVIDER=azure DRA_HARD_LIMIT=<ledger + budget> uv run --no-sync \
      python evals/ragas_deepeval.py RUN_DIR q003 q004 ...

Contexts are the distinct passages the agent retrieved (from its trajectory); the reference is
the study's gold answer. Writes RUN_DIR/ragas_deepeval.json.
"""

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import agent_evals as A  # noqa: E402
from deepeval.metrics import AnswerRelevancyMetric, ContextualRecallMetric, FaithfulnessMetric  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402
from langchain_core.outputs import Generation, LLMResult  # noqa: E402
from ragas import SingleTurnSample  # noqa: E402
from ragas.llms.base import BaseRagasLLM  # noqa: E402
from ragas.metrics import Faithfulness, LLMContextRecall  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.core.llm.budget import CallBudget  # noqa: E402
from app.core.llm.models import ModelFactory, Role  # noqa: E402

MAX_CONTEXTS = 20


class Judge:
    def __init__(self) -> None:
        s = get_settings()
        self.models = ModelFactory(s, CallBudget(s.hard_limit, s.ledger_path))
        self.client = self.models.client(Role.JUDGE)
        self.model = self.models.deployment(Role.JUDGE)
        self.calls = 0

    async def ask(self, prompt: str) -> str:
        self.calls += 1
        r = await self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0
        )
        return r.choices[0].message.content or ""


JUDGE = Judge()


class RagasJudge(BaseRagasLLM):
    async def agenerate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):  # type: ignore[no-untyped-def]
        text = await JUDGE.ask(prompt.to_string())
        return LLMResult(generations=[[Generation(text=text)]])

    def generate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):  # type: ignore[no-untyped-def]
        return asyncio.run(self.agenerate_text(prompt, n, temperature, stop, callbacks))

    def is_finished(self, response: LLMResult) -> bool:
        return True


class DeepEvalJudge(DeepEvalBaseLLM):
    def __init__(self) -> None:
        super().__init__(model="judge")

    def load_model(self) -> Any:
        return JUDGE.client

    def get_model_name(self) -> str:
        return JUDGE.model

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        text = await JUDGE.ask(prompt)
        if schema is None:
            return text
        m = re.search(r"\{.*\}", text, re.S)
        return schema.model_validate_json(m.group(0) if m else text)

    def generate(self, prompt: str, schema: Any = None) -> Any:
        return asyncio.run(self.a_generate(prompt, schema))


async def one(item: dict, q: dict, contexts: list[str]) -> dict:
    out: dict[str, Any] = {"item_id": item["item_id"], "contexts": len(contexts)}
    answer = item["output"] or ""
    sample = SingleTurnSample(
        user_input=item["input"],
        response=answer,
        retrieved_contexts=contexts,
        reference=item["reference"],
    )
    rj = RagasJudge()
    for name, metric in (("ragas_faithfulness", Faithfulness(llm=rj)), ("ragas_context_recall", LLMContextRecall(llm=rj))):
        try:
            out[name] = float(await asyncio.wait_for(metric.single_turn_ascore(sample), 90))
            print(name, out[name], "calls", JUDGE.calls, flush=True)
        except Exception as exc:  # a failed metric is recorded, never retried
            out[name] = None
            out[name + "_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    case = LLMTestCase(
        input=item["input"],
        actual_output=answer,
        expected_output=item["reference"],
        retrieval_context=contexts,
    )
    dj = DeepEvalJudge()
    for name, metric in (
        ("deepeval_faithfulness", FaithfulnessMetric(model=dj, async_mode=True, include_reason=False)),
        ("deepeval_contextual_recall", ContextualRecallMetric(model=dj, async_mode=True, include_reason=False)),
        ("deepeval_answer_relevancy", AnswerRelevancyMetric(model=dj, async_mode=True, include_reason=False)),
    ):
        try:
            await asyncio.wait_for(metric.a_measure(case), 90)
            out[name] = metric.score
            print(name, out[name], "calls", JUDGE.calls, flush=True)
        except Exception as exc:
            out[name] = None
            out[name + "_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    return out


async def main(run_dir: Path, ids: list[str]) -> None:
    man = json.loads((run_dir / "manifest.json").read_text())
    qs = A.questions()
    items = {
        r["item_id"]: r
        for r in map(json.loads, (run_dir / "items.jsonl").read_text().splitlines())
    }
    traces = A.load_spans(man["started_at"], man["ended_at"])
    roots = {A.norm(s["attributes"]["question"]): sp for sp in traces.values() for s in sp if s["name"] == "research.run"}
    results = []
    for i in ids:
        sp = roots[A.norm(items[i]["input"])]
        seen: dict[str, str] = {}
        for st in A.trajectory(sp):
            for c in A.chunks_of(st["result"]):
                seen.setdefault(c["chunk_id"], c.get("text", ""))
        contexts = list(seen.values())[:MAX_CONTEXTS]
        before = JUDGE.calls
        res = await one(items[i], qs[i], contexts)
        res["judge_calls"] = JUDGE.calls - before
        results.append(res)
        print(res, flush=True)
        (run_dir / "ragas_deepeval.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2:]))
