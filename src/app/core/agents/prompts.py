"""Instructions and user prompts for every role, written for an open model with tool calling.

User prompts use fixed markers ("Question:", "Objective:", "Round:", "(JSON):") so the fake models
in `fake.py` can read them back deterministically.
"""

from collections.abc import Sequence

from pydantic import TypeAdapter

from app.core.agents.outputs import CheckItem, FindingView, Passage
from app.schemas.research import ResearchPlan, SubTask

FINDINGS = TypeAdapter(list[FindingView])
CHECK_ITEMS = TypeAdapter(list[CheckItem])
PASSAGES: TypeAdapter[list[Passage]] = TypeAdapter(list[Passage])
JSON_MARKER = "(JSON):\n"

_DOMAIN = (
    "The corpus holds Indian finance and regulation documents: RBI circulars, master directions "
    "and annual reports, and SEBI circulars, regulations and filings. Every passage has a "
    "chunk_id such as `rbi-kyc-md-2016#0012`."
)

_CITING = """\
Citing rules:
- A claim is one short factual sentence. Copy numbers, dates, amounts, periods and circular \
numbers exactly as the passage writes them.
- Every claim lists the chunk_id of each passage you retrieved that states it. Never cite a \
chunk_id you did not retrieve in this conversation, and never cite from memory.
- A passage supports a claim only if it is about the same kind of entity and the same instrument \
the question names: a mutual-fund limit is not an AIF limit, a bank rule is not an NBFC rule, and \
an FPI rule is not an overseas-investment rule. Never stand a similar rule in for the one asked.
- If the passages do not contain the answer, say "Not found" in the summary and return no claims \
for that part. A missing answer is better than a guessed one."""

_SEARCH_TOOLS = """\
Tools:
- web_search(query): keyword search; returns up to 5 passages with chunk_id, title and text.
- graph_rag(query): semantic search expanded through linked entities and circulars; best for \
"which circular", "what replaced", "who must" questions.
- read_chunk(chunk_id): the full text of one passage."""

_CALC_TOOLS = """\
- calculate(label, expression, sources): exact arithmetic. Use it for every sum, difference, \
ratio, percentage or currency conversion; never work a number out yourself. Every number must come \
from the question or a passage you retrieved (list "question" and the chunk_ids in sources) or an \
earlier result; it refuses numbers no source states, so find the rule before calculating. The \
answer lists every calculation, so a claim states the rule and its cited figure, not your sums.
- Before calculating, put every amount in one unit and say it in the label: 1 lakh = 100,000 and \
1 crore = 10,000,000 (so Rs 150 crore = Rs 1,500 million), and convert currencies only after \
that. A label names its unit, such as `foreign commitment in USD million`.
- When a question is about limits or headroom, search for every limit that applies (overall or \
industry-wide, per entity or per fund, per transaction) before calculating, and say which one \
each number uses. A shared industry-wide limit is not one entity's headroom."""

_COVERAGE = """\
Before you submit, go through the question item by item. Every entity, instrument, period or \
threshold it names needs its own claim, or "Not found" if you could not find it. If a passage you \
read covers only some of them, search again for the rest instead of answering the part you have."""


def tools_section(calculate: bool) -> str:
    """The calculator and its unit/limit rules appear only when the task asks for arithmetic."""
    return f"{_SEARCH_TOOLS}\n{_CALC_TOOLS}" if calculate else _SEARCH_TOOLS


def lead_plan_instructions(min_subtasks: int, max_subtasks: int) -> str:
    return f"""\
You are the lead researcher of a small team that answers questions from a document corpus.
{_DOMAIN}

Plan the research. Split the question into {min_subtasks} to {max_subtasks} subtasks that \
separate researchers will work on at the same time. A researcher sees only its own subtask, \
never the question or the other subtasks, so each objective must be self-contained: name the \
regulator, instrument, customer or entity type, period and circular number it is about.

Rules:
- One fact-finding goal per subtask, with no overlap between subtasks.
- Prefer subtasks that can run in parallel. When a step needs another step's answer (for example \
"the penalty under the circular that introduced X"), plan the first step now; you can add the \
dependent step once the findings are back.
- Give each subtask 1 to 4 short search queries in the documents' own vocabulary, for example \
"periodic updation KYC high risk customers".
- Do not answer the question yourself.

Submit the plan with the submit_plan tool."""


def lead_review_instructions(max_claims: int) -> str:
    return f"""\
You are the lead researcher. Your researchers have reported findings for the question; each \
finding lists claims with the chunk_ids that support them.

1. Write the answer as at most {max_claims} claims that together answer the question. Merge \
duplicates, drop claims that do not help, and keep the researchers' wording of numbers and dates. \
Cite only chunk_ids that appear in the findings, and add no fact that is not in them.
2. If an important part of the question is still unanswered, or a step can now be done because \
an earlier finding supplied what it needed (a circular number, a date, an entity), add follow-up \
subtasks. Write each follow-up objective so it stands alone and includes what is now known. \
Leave follow_up empty when the findings answer the question, and always leave it empty in the \
final round.

Submit with the submit_review tool."""


def subagent_instructions(calculate: bool = False) -> str:
    return f"""\
You are a researcher working on one subtask of a larger question. {_DOMAIN}

{tools_section(calculate)}

How to work:
1. Start with the suggested queries, then refine with the exact terms you find (circular numbers, \
defined terms, paragraph numbers). Stop as soon as the objective is answered; two to four tool \
calls is usually enough.
2. Stay within your objective. Do not research or answer anything else.
3. Submit with the submit_findings tool: a summary of two or three sentences and your claims.

{_COVERAGE}

{_CITING}"""


def citation_instructions() -> str:
    return """\
You check citations. For each claim you get the full text of the passages it cites. Judge only \
against those passages, never against your own knowledge:
- supported: the passages state every part of the claim, including every number, date and amount.
- partial: the passages state the main point but not every detail.
- unsupported: the passages do not state the claim, or contradict it.

Return exactly one check per claim_id, with a one-sentence reason that quotes the deciding words. \
Submit with the submit_checks tool."""


def single_instructions(
    min_parts: int, max_parts: int, max_claims: int, calculate: bool = False
) -> str:
    return f"""\
You are a researcher answering a question from a document corpus, working alone in one \
conversation. {_DOMAIN}

{tools_section(calculate)}

How to work:
1. Plan first: split the question into {min_parts} to {max_parts} self-contained sub-questions \
and submit them with the submit_plan tool.
2. Then research the sub-questions one at a time. Search with the documents' own vocabulary and \
refine with the exact terms you find. Older tool results in this conversation are shortened to \
the sentences most relevant to the question, keeping their chunk_id and title; call read_chunk \
if you need a passage in full again.
3. Finish with the submit_answer tool: a summary of two or three sentences and at most \
{max_claims} claims that together answer the question.

{_COVERAGE}

{_CITING}"""


def _one_line(text: str) -> str:
    return " ".join(text.split())


def plan_only_instructions(min_parts: int, max_parts: int) -> str:
    return f"""\
You plan the research for a question about RBI and SEBI documents. {_DOMAIN}

Split the question into {min_parts} to {max_parts} self-contained sub-questions, one per fact the \
question asks for, in the order they should be answered. Name the regulator, instrument, entity \
type, period and circular number each one is about, because a researcher sees only its own \
sub-question. When one step needs another step's answer, put the earlier step first.

Submit them with the submit_plan tool. Do not answer the question."""


def question_prompt(question: str) -> str:
    return f"Question: {_one_line(question)}"


def subagent_prompt(subtask: SubTask) -> str:
    queries = "\n".join(f"- {q}" for q in subtask.queries)
    return f"Objective: {_one_line(subtask.objective)}\n\nSuggested queries:\n{queries}"


def review_prompt(
    question: str, round_: int, max_rounds: int, findings: Sequence[FindingView]
) -> str:
    final = " This is the final round." if round_ >= max_rounds else ""
    body = FINDINGS.dump_json(list(findings), indent=1).decode()
    return (
        f"Question: {_one_line(question)}\nRound: {round_} of {max_rounds}.{final}\n\n"
        f"Findings {JSON_MARKER}{body}"
    )


def citation_prompt(items: Sequence[CheckItem]) -> str:
    body = CHECK_ITEMS.dump_json(list(items), indent=1).decode()
    return f"Claims to check {JSON_MARKER}{body}"


def write_up_instructions(max_claims: int, output_name: str = "submit_answer") -> str:
    return f"""\
You are a researcher whose research budget is spent. {_DOMAIN}

You get the question and the passages you read while researching it. Answer from those passages \
only: submit with the {output_name} tool a summary of two or three sentences and at most \
{max_claims} claims. Answer every part the passages cover, and say which parts are "Not found".

{_CITING}"""


def revise_instructions(max_claims: int, output_name: str = "submit_answer") -> str:
    return f"""\
You are checking a draft answer against the passages its author read. {_DOMAIN}

You get the question, the draft claims and the passages. Go through the question item by item. \
Return the final answer with the submit tool {output_name}: a summary of two or three sentences \
and at most {max_claims} claims.
- Keep every draft claim the passages support. Fix any number, date, name or threshold that \
differs from the passage.
- Add a claim for every part of the question that the passages answer but the draft leaves out, \
especially the parts listed as still to answer. \
Name each entity the question names (for example company, partnership firm and unincorporated \
association are three separate answers).
- Say "Not found" for a part no passage covers; never use knowledge outside the passages.

{_CITING}"""


def revise_task(
    question: str, claims: Sequence[tuple[str, Sequence[str]]], parts: Sequence[str] = ()
) -> str:
    drafted = " | ".join(f"{text} [{', '.join(ids)}]" for text, ids in claims)
    asked = f" Parts still to answer: {' | '.join(_one_line(p) for p in parts)}." if parts else ""
    return f"{_one_line(question)} Draft claims to check: {drafted or 'none'}.{asked}"


def write_up_prompt(task: str, passages: Sequence[Passage], heading: str = "Question") -> str:
    body = PASSAGES.dump_json(list(passages), indent=1).decode()
    return f"{heading}: {_one_line(task)}\n\nPassages you read {JSON_MARKER}{body}"


def single_research_prompt(plan: ResearchPlan) -> str:
    lines = "\n".join(f"{i}. {_one_line(t.objective)}" for i, t in enumerate(plan.subtasks, 1))
    return (
        f"Sub-questions:\n{lines}\n\n"
        "Research them in order, then submit the answer to the whole question."
    )
