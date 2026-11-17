"""Plain-text heuristics shared by the fake models, plan padding and quote selection.

Everything here is deterministic: word overlap, sentence picking and a rule-based question splitter.
"""

import re
from collections.abc import Iterable, Sequence

from app.core.agents.outputs import DraftClaim

_STOP_TEXT = """
    a an the of for to in on at by with from and or is are was were be been being this that
    these those it its as into within under over than then there their what which who whom whose
    when where why how does do did can could shall should will would may might must has have had
    per each any all such other about between also only if so whether same respectively"""
STOPWORDS = frozenset(_STOP_TEXT.split())
_QUESTION_WORDS = r"what|which|who|whom|when|where|why|how|is|are|does|do|did|can|list|name"
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_SENTENCE_END = re.compile(
    r"(?<!\bRs\.)(?<!\bNo\.)(?<!\bviz\.)(?<!\bi\.e\.)(?<!\be\.g\.)(?<=[.!?])\s+(?=[A-Z0-9(\"'])"
)
_CIRCULAR = re.compile(r"\b[A-Z][A-Za-z.]*(?:/[A-Za-z0-9.()-]+){2,}")
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9&]{1,9}s?\b")
_PROPER = re.compile(r"\b[A-Z][a-z]+(?:\s+(?:of\s+|and\s+)?[A-Z][a-z]+)+")
_AMOUNT = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
# Last-resort research angles, used only when the question has too few parts and entities.
_ANGLES = (
    "Definitions and scope relevant to: {q}",
    "Deadlines, limits and numbers relevant to: {q}",
    "Exceptions, penalties and later amendments relevant to: {q}",
)


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _norm(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def content_words(text: str) -> set[str]:
    return {_norm(w) for w in tokens(text) if w not in STOPWORDS and (len(w) > 1 or w.isdigit())}


def keywords(text: str, n: int = 8) -> list[str]:
    """Content words in order of appearance, for search queries."""
    words = [w for w in tokens(text) if w not in STOPWORDS and len(w) > 1]
    return list(dict.fromkeys(words))[:n]


def numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text.replace(",", "")))


def overlap(claim: str, text: str) -> float:
    """Share of the claim's content words that appear in the text."""
    words = content_words(claim)
    return len(words & content_words(text)) / len(words) if words else 0.0


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(" ".join(text.split())) if s.strip()]


def best_sentences(text: str, query: str, n: int = 2) -> list[str]:
    """The n sentences sharing most content words with the query, in their original order."""
    sents = sentences(text)
    q = content_words(query)
    ranked = sorted(range(len(sents)), key=lambda i: (-len(q & content_words(sents[i])), i))
    return [sents[i] for i in sorted(ranked[:n])]


def entities(text: str) -> list[str]:
    """Circular numbers, acronyms, capitalised names and numbers, most specific first."""
    found = [
        *_CIRCULAR.findall(text),
        *_ACRONYM.findall(text),
        *_PROPER.findall(text),
        *_AMOUNT.findall(text),
    ]
    out: dict[str, str] = {}
    for e in found:
        if e.lower() not in STOPWORDS and not re.match(rf"(?i)^(?:{_QUESTION_WORDS})\b", e):
            out.setdefault(e.lower(), e)
    return list(out.values())


def _clean(question: str) -> str:
    q = " ".join(question.split())
    q = re.sub(r"(?i),?\s*respectively\b", "", q)
    return q.strip().rstrip("?.!").strip()


def _compare(part: str) -> list[str] | None:
    patterns = (
        r"(?i)^(?:compare|contrast)\s+(.+?)\s+(?:with|to|against|and|versus|vs\.?)\s+(.+)$",
        r"(?i)^how (?:does|do|did) (.+?) compare (?:with|to|against) (.+)$",
        r"(?i)^.*?differences? between (.+?) and (.+)$",
    )
    for pattern in patterns:
        if m := re.match(pattern, part):
            return [m.group(1), m.group(2)]
    return None


def _enumeration(part: str) -> list[str] | None:
    """`... for A, B and C` -> one sub-question per item, keeping the shared prefix."""
    m = re.match(r"(?i)^(.*\b(?:for|of|in|under|by|across|to)\s+)(.+)$", part)
    if not m:
        return None
    prefix, tail = m.groups()
    items = [i for i in re.split(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", tail) if i]
    if len(items) < 2 or any(len(i.split()) > 6 for i in items):
        return None
    return [prefix + item for item in items]


def split_question(question: str) -> list[str]:
    """Split a question into sub-questions on ';', '?', 'and <question word>', comparisons and
    enumerations. Returns at least the whole question."""
    q = _clean(question)
    parts = [p.strip(" ,") for p in re.split(r"[;?]\s*", q) if p.strip(" ,")]
    clauses: list[str] = []
    for part in parts:
        clauses += re.split(rf"(?i),?\s+and\s+(?=(?:{_QUESTION_WORDS})\b)", part)
    subs: list[str] = []
    for clause in clauses:
        subs += _compare(clause) or _enumeration(clause) or [clause]
    out = list(dict.fromkeys(s.strip(" ,") for s in subs if len(content_words(s)) >= 2))
    return out or [q]


def padding_objectives(question: str) -> list[str]:
    """Entity-focused objectives, then the whole question, then generic angles: the candidates
    for padding a plan up to its minimum size."""
    q = _clean(question)
    focused = [f"What the documents say about {e}, for: {q}" for e in entities(q)]
    return [*focused, q, *(a.format(q=q) for a in _ANGLES)]


def default_queries(objective: str) -> list[str]:
    return list(dict.fromkeys([objective, " ".join(keywords(objective, 6))]))[:2]


def merge_claims(question: str, claims: Iterable[DraftClaim], cap: int = 8) -> list[DraftClaim]:
    """Dedupe claims by text (merging their citations), most relevant to the question first."""
    merged: dict[str, DraftClaim] = {}
    for c in claims:
        key = " ".join(tokens(c.text))
        if key in merged:
            ids = list(dict.fromkeys([*merged[key].chunk_ids, *c.chunk_ids]))
            merged[key] = DraftClaim(text=merged[key].text, chunk_ids=ids)
        else:
            merged[key] = c
    ranked = sorted(merged.values(), key=lambda c: -overlap(question, c.text))
    return ranked[:cap]


_CALC_WORDS = re.compile(
    r"(?i)\b(calculat\w*|compute\b|headroom|how much (?:more|less|can|could|would)|"
    r"what (?:is|would be) the (?:total|sum|difference|ratio|percentage|amount)|in total|"
    r"combined|convert\w*|per cent of|percentage of|how many times|difference between|"
    r"at most how much|maximum (?:amount|permissible)|exceed by)\b"
)


def asks_calculation(task: str) -> bool:
    """True when the task asks for arithmetic: sums, ratios, conversions, headroom."""
    return bool(_CALC_WORDS.search(task))


def uncovered(
    parts: Iterable[str], claim_texts: Iterable[str], threshold: float = 0.45
) -> list[str]:
    """The parts of a question that no claim covers: under `threshold` of the part's content words
    appear across the claims (2026-11-17: a 4-part question was answered with one claim)."""
    claimed = content_words(" ".join(claim_texts))
    return [p for p in parts if (w := content_words(p)) and len(w & claimed) / len(w) < threshold]


def best_sentences_for(text: str, queries: Sequence[str], n: int = 3) -> list[str]:
    """The `n` sentences that share most content words with each query, in original order.

    Compacting against the whole question kept 2 sentences and lost 22% of the gold facts (51
    answers); the best sentences for every sub-question keep most of them."""
    sents = sentences(text)
    keep: set[int] = set()
    for query in queries:
        words = content_words(query)
        ranked = sorted(range(len(sents)), key=lambda i: (-len(words & content_words(sents[i])), i))
        keep.update(ranked[:n])
    return [sents[i] for i in sorted(keep)]
