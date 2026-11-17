"""A real embedding model and a cross-encoder re-ranker, both run locally through fastembed.

The model files are downloaded once into `data/models/`. Passage vectors are cached on disk by
model and text hash (`data/index/`), so a restart embeds only chunks it has not seen.
"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed_query(self, text: str) -> list[float]: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:32]


class FastEmbedder:
    """`BAAI/bge-small-en-v1.5` by default: 384 dimensions, L2-normalised, on the CPU."""

    def __init__(self, model: str, models_dir: Path, cache_dir: Path) -> None:
        from fastembed import TextEmbedding

        self.model = model
        self._model: Any = TextEmbedding(model_name=model, cache_dir=str(models_dir))
        self.dim = len(next(iter(self._model.query_embed(["dimension probe"]))))
        cache_dir.mkdir(parents=True, exist_ok=True)
        stem = model.replace("/", "--")
        self._vectors_path = cache_dir / f"{stem}.npy"
        self._keys_path = cache_dir / f"{stem}.keys.json"
        self._keys: list[str] = []
        self._vectors = np.zeros((0, self.dim), dtype=np.float32)
        if self._vectors_path.exists() and self._keys_path.exists():
            self._keys = json.loads(self._keys_path.read_text(encoding="utf-8"))
            self._vectors = np.load(self._vectors_path)
        self._index = {k: i for i, k in enumerate(self._keys)}

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self._model.query_embed([text])))]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [_key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._index]
        if missing:
            new = np.asarray(
                list(self._model.passage_embed([texts[i] for i in missing], batch_size=64)),
                dtype=np.float32,
            )
            for i in missing:
                if keys[i] not in self._index:
                    self._index[keys[i]] = len(self._keys)
                    self._keys.append(keys[i])
            self._vectors = np.vstack([self._vectors, new]) if len(self._vectors) else new
            self._save()
        return [self._vectors[self._index[k]].tolist() for k in keys]

    def _save(self) -> None:
        tmp = self._vectors_path.with_suffix(".tmp.npy")
        np.save(tmp, self._vectors)
        tmp.replace(self._vectors_path)
        self._keys_path.write_text(json.dumps(self._keys), encoding="utf-8")


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A cross-encoder reads the query and each passage together: slower, much more precise."""

    def __init__(self, model: str, models_dir: Path) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = model
        self._model: Any = TextCrossEncoder(model_name=model, cache_dir=str(models_dir))

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(passages), batch_size=32)]
