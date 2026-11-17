"""Rescue: a claim the citation agent drops is re-cited when a retrieved passage states it.

Of 50 claims dropped from 103 answers, 30 held a gold fact. Two causes: the checker skipped it
("not checked", counted as unsupported), or the agent cited the wrong passage although another
retrieved passage states it. Both are fixed without a model: a claim is kept when some retrieved or
freshly searched passage holds every number in it and at least 60% of its content words (the offline
checker's own rule). A skipped claim that cannot be re-cited is kept as partial, never dropped.
"""

from app.core.agents.context import RunState
from app.core.agents.text import best_sentences, numbers, overlap, sentences, tokens
from app.schemas.corpus import SearchHit
from app.schemas.research import Citation, Claim, ClaimCheck, Verdict

SUPPORTED_AT = 0.7  # of the claim's words in one sentence of the passage
_NEGATION = frozenset(
    [
        "not",
        "no",
        "never",
        "none",
        "cannot",
        "prohibited",
        "prohibit",
        "prohibits",
        "barred",
        "without",
        "neither",
        "nor",
        "except",
    ]
)
SEARCH_K = 5
NOT_CHECKED = "not checked"


_NUMBER_WORDS = frozenset(
    [
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "fifteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "hundred",
        "thousand",
        "lakh",
        "crore",
        "million",
        "billion",
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "half",
        "quarter",
        "monthly",
        "quarterly",
        "annual",
        "annually",
        "daily",
        "weekly",
        "yearly",
    ]
)


def figures(text: str) -> set[str]:
    """The digits and the spelled-out number words of a text ("5", "five", "monthly")."""
    return numbers(text) | (_NUMBER_WORDS & set(tokens(text)))


def _negated(text: str) -> bool:
    return bool(_NEGATION & set(tokens(text))) or "n't" in text


def states(claim: str, text: str) -> bool:
    """True when one sentence of the text holds most of the claim's words, with the same polarity
    (a passage that forbids what the claim says is not support), and the text holds every number."""
    if numbers(claim) - numbers(text):
        return False
    if (_NUMBER_WORDS & set(tokens(claim))) - set(tokens(text)):  # "five years" is not "two years"
        return False
    return any(
        overlap(claim, s) >= SUPPORTED_AT and _negated(claim) == _negated(s)
        for s in sentences(text)
    )


def recite(claim: Claim, hit: SearchHit) -> Claim:
    citation = Citation(
        chunk_id=hit.chunk_id,
        doc_id=hit.doc_id,
        title=hit.title,
        url=str(hit.url),
        quote=" ".join(best_sentences(hit.text, claim.text, 1)),
    )
    return claim.model_copy(update={"citations": [citation]})


async def rescue(
    state: RunState, draft: list[Claim], checks: list[ClaimCheck]
) -> tuple[list[Claim], list[ClaimCheck]]:
    """Claims and checks in the draft's order, with dropped claims re-cited or kept as partial."""
    claims: list[Claim] = []
    out: list[ClaimCheck] = []
    for claim, check in zip(draft, checks, strict=True):
        if check.verdict != Verdict.UNSUPPORTED:
            claims.append(claim)
            out.append(check)
            continue
        pool = list(state.retrieved.values())
        found = next((h for h in pool if states(claim.text, h.text)), None)
        if found is None:
            pool = await state.tools.web_search(claim.text, k=SEARCH_K)
            found = next((h for h in pool if states(claim.text, h.text)), None)
        if found is not None:
            state.retrieved[found.chunk_id] = found
            claims.append(recite(claim, found))
            out.append(
                ClaimCheck(
                    claim_id=claim.id,
                    verdict=Verdict.SUPPORTED,
                    chunk_ids=[found.chunk_id],
                    reason=f"re-cited: {found.chunk_id} holds its numbers and most of its words",
                )
            )
        elif check.reason == NOT_CHECKED:
            claims.append(claim)
            out.append(check.model_copy(update={"verdict": Verdict.PARTIAL}))
        else:
            claims.append(claim)
            out.append(check)
    return claims, out
