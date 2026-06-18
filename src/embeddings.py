"""Text embeddings and similarity for vector-based candidate generation.

Two backends, mirroring the LLM abstraction:

* ``LocalEmbedder`` — a deterministic, dependency-free hashed bag-of-words
  vectorizer. Always available, so vector search works fully offline. It
  captures lexical overlap rather than deep semantics, which is enough to
  surface related movies in this prototype.
* ``LMStudioEmbedder`` — calls LM Studio's OpenAI-compatible ``/v1/embeddings``
  endpoint for real semantic embeddings.

Note: Anthropic has no first-party embeddings API; Voyage AI is the recommended
hosted option for Claude users. Point ``EMBEDDING_PROVIDER=lmstudio`` at a local
embedding model, or leave it ``local`` for offline use.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from .config import EmbeddingProvider, Settings, get_settings

Vector = list[float]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _normalize(vec: Vector) -> Vector:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Cosine similarity of two equal-length vectors (0 if either is zero)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[Vector]:  # pragma: no cover - interface
        ...


class LocalEmbedder:
    """Deterministic hashed bag-of-words embedder (offline, no dependencies)."""

    name = "local"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[Vector]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> Vector:
        vec = [0.0] * self.dim
        for token in _tokenize(text):
            # hashlib (not the salted builtin hash) keeps this reproducible
            # across processes and test runs.
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
        return _normalize(vec)


class LMStudioEmbedder:
    name = "lmstudio"

    def __init__(self, settings: Settings):
        from openai import OpenAI

        self._client = OpenAI(
            base_url=settings.lmstudio_base_url,
            api_key=settings.lmstudio_api_key,
        )
        self._model = settings.embedding_model

    def embed(self, texts: list[str]) -> list[Vector]:
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in resp.data]


def get_embedder(settings: Settings | None = None) -> Embedder:
    settings = settings or get_settings()
    if settings.effective_embedding_provider() == EmbeddingProvider.LMSTUDIO:
        return LMStudioEmbedder(settings)
    return LocalEmbedder(settings.embedding_dim)
