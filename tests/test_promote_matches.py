"""Promotion of approved candidates into typed Neo4J relationships."""

from __future__ import annotations

import pytest

from src.promote_matches import build_promotion
from src.schemas import CandidateMatch, MatchType, NodeRef


def _character_candidate(rel="PARALLEL_ARC") -> CandidateMatch:
    return CandidateMatch(
        match_type=MatchType.CHARACTER_CHARACTER,
        source_ref=NodeRef(label="Character", id="the-matrix-neo", name="Neo"),
        target_ref=NodeRef(label="Character", id="the-truman-show-truman-burbank", name="Truman Burbank"),
        relationship=rel,
        rationale="Both follow identity awakening through painful truth.",
        confidence=0.6,
    )


def test_build_promotion_shape_and_provenance():
    cypher, params = build_promotion(_character_candidate())
    assert "MERGE (a:Character {id: $aid})" in cypher
    assert "MERGE (b:Character {id: $bid})" in cypher
    assert "[r:PARALLEL_ARC]" in cypher
    assert "r.source = 'ai+user'" in cypher
    assert "r.explanation = $explanation" in cypher
    assert "r.created_at = $created_at" in cypher
    assert params["aid"] == "the-matrix-neo"
    assert params["explanation"].startswith("Both follow")


def test_build_promotion_rejects_unsafe_relationship():
    with pytest.raises(ValueError):
        build_promotion(_character_candidate(rel="REL]->() DETACH DELETE n //"))
