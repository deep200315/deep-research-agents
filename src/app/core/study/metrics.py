"""Answer metrics: fact recall, citation precision/recall against gold passages and bootstrap
intervals.

All text comparisons go through `normalise`, so "Rs. 5 lakh", "Rs 5 lakh", "₹5 lakh" and
"INR 5 lakh" are the same string, as are the different unicode dashes and quotes.
"""

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from app.core.retrieval.base import CorpusReader
from app.schemas.study import GoldFact, GoldSource, Interval

COVER_THRESHOLD = 0.6  # share of a gold passage's word tokens a chunk must contain to hit it
RESAMPLES = 2000
SEED = 0

_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"))
_QUOTES = str.maketrans(
    {
        **dict.fromkeys("\u2018\u2019\u201a\u201b\u2032", "'"),
        **dict.fromkeys("\u201c\u201d\u201e\u201f\u2033", '"'),
    }
)
_RUPEES = re.compile(r"(?:₹|(?<![a-z0-9])(?:rs|inr)(?![a-z])\.?)\s*")
_WORD = re.compile(r"\w+")


def normalise(text: str) -> str:
    """Lower-case, unify dashes, quotes and rupee spellings, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).lower().translate(_DASHES).translate(_QUOTES)
    text = _RUPEES.sub("rs ", text)
    return " ".join(text.split())


def fact_hits(answer: str, facts: Sequence[GoldFact]) -> list[str]:
    """Statements of the facts the answer states (any alternative found as a substring)."""
    text = normalise(answer)
    return [f.statement for f in facts if any(normalise(alt) in text for alt in f.any_of)]


def fact_recall(answer: str, facts: Sequence[GoldFact]) -> float:
    return len(fact_hits(answer, facts)) / len(facts)


def covers(chunk_text: str, passage: str) -> bool:
    """True when the chunk holds at least 60% of the passage's word tokens (with multiplicity)."""
    wanted = Counter(_WORD.findall(normalise(passage)))
    total = sum(wanted.values())
    if total == 0:
        return False
    found = wanted & Counter(_WORD.findall(normalise(chunk_text)))
    return sum(found.values()) >= COVER_THRESHOLD * total


def citation_scores(
    cited_chunk_ids: Sequence[str], sources: Sequence[GoldSource], corpus: CorpusReader
) -> tuple[float | None, float]:
    """(precision, recall) of the cited chunks against the gold passages.

    A cited chunk hits a gold source when it is from the same document and covers the passage.
    Precision is None when nothing was cited. Unknown chunk ids count as cited and missing.
    """
    chunks = [corpus.chunk(cid) for cid in cited_chunk_ids]
    hits = [
        [
            c is not None
            and c.doc_id == s.doc_id
            and s.passage is not None
            and covers(c.text, s.passage)
            for s in sources
        ]
        for c in chunks
    ]
    precision = sum(any(row) for row in hits) / len(hits) if hits else None
    recall = sum(any(row[j] for row in hits) for j in range(len(sources))) / len(sources)
    return precision, recall


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (q in 0..1) of a non-empty sequence."""
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def bootstrap_ci(
    values: Sequence[float], *, resamples: int = RESAMPLES, seed: int = SEED
) -> Interval:
    """95% percentile bootstrap interval for the mean of a non-empty sequence."""
    if not values:
        raise ValueError("bootstrap needs at least one value")
    rng = random.Random(seed)
    n = len(values)
    means = [sum(rng.choices(values, k=n)) / n for _ in range(resamples)]
    return Interval(low=quantile(means, 0.025), high=quantile(means, 0.975))


def paired_bootstrap_ci(
    a: Sequence[float], b: Sequence[float], *, resamples: int = RESAMPLES, seed: int = SEED
) -> Interval:
    """95% bootstrap interval for mean(a - b), resampling pairs together."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    return bootstrap_ci(diffs, resamples=resamples, seed=seed)


def paired_ratio_ci(
    a: Sequence[float], b: Sequence[float], *, resamples: int = RESAMPLES, seed: int = SEED
) -> Interval | None:
    """95% bootstrap interval for mean(a) / mean(b), resampling pairs together; None when a
    resample's denominator is 0 (the ratio is undefined there)."""
    if len(a) != len(b) or not a:
        raise ValueError("a ratio interval needs pairs")
    rng = random.Random(seed)
    n = len(a)
    ratios = []
    for _ in range(resamples):
        picks = rng.choices(range(n), k=n)
        denominator = sum(b[i] for i in picks)
        if denominator == 0:
            return None
        ratios.append(sum(a[i] for i in picks) / denominator)
    return Interval(low=quantile(ratios, 0.025), high=quantile(ratios, 0.975))
