"""Embeddings: local embedder determinism and cosine similarity."""

from __future__ import annotations

from src.embeddings import LocalEmbedder, cosine_similarity, get_embedder


def test_local_embedder_is_deterministic():
    a = LocalEmbedder(dim=128).embed(["a dream within a dream"])[0]
    b = LocalEmbedder(dim=128).embed(["a dream within a dream"])[0]
    assert a == b  # reproducible across instances/processes


def test_local_embedder_respects_dim():
    vec = LocalEmbedder(dim=64).embed(["hello world"])[0]
    assert len(vec) == 64


def test_local_embedder_is_l2_normalized():
    vec = LocalEmbedder(dim=128).embed(["some text here"])[0]
    norm = sum(v * v for v in vec) ** 0.5
    assert abs(norm - 1.0) < 1e-9


def test_cosine_identical_is_one():
    vec = LocalEmbedder().embed(["identity and memory"])[0]
    assert abs(cosine_similarity(vec, vec) - 1.0) < 1e-9


def test_cosine_disjoint_is_zero():
    embedder = LocalEmbedder()
    a = embedder.embed(["space dream identity"])[0]
    b = embedder.embed(["cooking recipe kitchen"])[0]
    assert cosine_similarity(a, b) == 0.0


def test_similar_texts_rank_above_dissimilar():
    embedder = LocalEmbedder()
    base = embedder.embed(["a thief enters the dream world"])[0]
    similar = embedder.embed(["a thief enters the dream world to steal"])[0]
    different = embedder.embed(["a chef cooks dinner in a kitchen"])[0]
    assert cosine_similarity(base, similar) > cosine_similarity(base, different)


def test_get_embedder_defaults_to_local(settings):
    assert get_embedder(settings).name == "local"
