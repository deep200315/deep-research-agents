"""Grades one answer against a question's gold answer and gold facts.

The prompt is a `JudgeInput` as JSON. With the fake provider the model is a `FunctionModel` running
`_fake_judge` (a rule on fact recall); otherwise every call goes through `ModelFactory`'s budgeted
client, so each one spends HARD_LIMIT.

The grade comes back as prompted JSON text, not a tool call, so any chat model can judge, and each
judgment is exactly one request: an output that does not parse is recorded, never retried.
"""

from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.usage import UsageLimits

from app.core.llm.models import ModelFactory, Role
from app.core.study.metrics import fact_hits
from app.schemas.corpus import Frozen
from app.schemas.study import GoldFact, JudgeLabel, JudgeVerdict, StudyQuestion

RUBRIC = """\
You grade answers to research questions about Indian finance and regulation (RBI, SEBI).
The user message is JSON with: "question", "gold_answer", "facts" (each with a "statement" and
"any_of", accepted wordings of it) and "answer", the answer to grade.

Grade the answer only against the gold answer and the facts, never against your own knowledge.
A fact counts as stated when the answer states it in any wording, including an equivalent figure
or date format (for example "Rs. 5 lakh" and "INR 500,000"). Extra correct detail is fine.

- "correct": the answer states every fact and nothing in it contradicts the gold answer.
- "partial": the answer states at least half of the facts and nothing in it contradicts the gold
  answer.
- "incorrect": anything else, including an answer that contradicts the gold answer on any point,
  an empty answer, or one that declines to answer.

Give the reason in one or two sentences, naming the facts that are missing or wrong.
"""


class JudgeInput(Frozen):
    question: str
    gold_answer: str
    facts: list[GoldFact]
    answer: str


class _Grade(Frozen):
    label: JudgeLabel
    reason: str


def fake_grade(answer: str, facts: list[GoldFact]) -> _Grade:
    """The rule the fake judge uses: all facts correct, at least half partial, else incorrect."""
    hit = len(fact_hits(answer, facts))
    label: JudgeLabel
    if hit == len(facts):
        label = "correct"
    elif 2 * hit >= len(facts):
        label = "partial"
    else:
        label = "incorrect"
    return _Grade(label=label, reason=f"Rule-based: {hit} of {len(facts)} gold facts found.")


def _prompt(messages: list[ModelMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    return part.content
    raise ValueError("the judge got no text prompt")


def _fake_judge(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    payload = JudgeInput.model_validate_json(_prompt(messages))
    grade = fake_grade(payload.answer, payload.facts)
    return ModelResponse(parts=[TextPart(grade.model_dump_json())])


class Judge:
    def __init__(self, models: ModelFactory) -> None:
        self.models = models
        self.agent = Agent(
            models.model(Role.JUDGE, _fake_judge),
            output_type=PromptedOutput(_Grade),
            instructions=RUBRIC,
            name="judge",
            retries=0,
        )

    @property
    def model_name(self) -> str:
        return self.models.model_name(Role.JUDGE)

    async def judge(self, question: StudyQuestion, answer: str) -> JudgeVerdict:
        if not answer.strip():  # nothing to grade: no model call
            return JudgeVerdict(label="incorrect", reason="No answer.", fake=self.models.fake)
        payload = JudgeInput(
            question=question.question,
            gold_answer=question.gold_answer,
            facts=question.facts,
            answer=answer,
        )
        try:
            result = await self.agent.run(
                payload.model_dump_json(indent=2), usage_limits=UsageLimits(request_limit=1)
            )
        except (UnexpectedModelBehavior, UsageLimitExceeded) as error:
            return JudgeVerdict(
                label="incorrect",
                reason=f"Judge output could not be parsed: {error.message[:200]}",
                fake=self.models.fake,
            )
        grade = result.output
        return JudgeVerdict(label=grade.label, reason=grade.reason, fake=self.models.fake)
