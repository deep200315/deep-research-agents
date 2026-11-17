"""Tokenizer, and a deterministic hashing embedder: no model download, same vector everywhere."""

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise

# Words, with their inner `.`, `/` and `-` kept: "2024-25", "rbi/2024-25/12", "no.12". The rupee
# sign is a token of its own.
_TOKEN = re.compile(r"₹|\w+(?:[./-]\w+)*")

# fmt: off
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has", "have", "in",
        "is", "it", "its", "may", "of", "on", "or", "shall", "such", "that", "the", "their", "them",
        "these", "this", "those", "to", "under", "was", "were", "which", "will", "with",
    }
)
# fmt: on


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@lru_cache(maxsize=1 << 18)
def _hash(feature: str) -> int:
    return int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")


class HashingEmbedder:
    """Signed feature hashing of unigrams and bigrams, sublinear tf, L2-normalised."""

    def __init__(self, dim: int = 1024) -> None:
        if dim < 2:
            raise ValueError("dim must be at least 2")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        tokens = tokenize(text)
        features = Counter(tokens)
        features.update(f"{a} {b}" for a, b in pairwise(tokens))
        vec = [0.0] * self.dim
        for feature, tf in features.items():
            h = _hash(feature)
            vec[h % self.dim] += (1.0 + math.log(tf)) * (1.0 if h >> 63 else -1.0)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]
