"""Neo4J statement generation (offline, no database required)."""

from __future__ import annotations

import pytest

from src.load_to_neo4j import CONSTRAINTS, Neo4jClient, _safe_ident, connect
from src.schemas import (
    CharacterProfile,
    FeedbackDecision,
    MovieProfile,
    NodeRef,
    Pattern,
    PatternRelation,
    Theme,
    Trope,
    UserFeedback,
    VisualMotif,
)


class CapturingClient(Neo4jClient):
    """Collects the statements that would run instead of printing them."""

    def __init__(self, settings):
        super().__init__(settings)
        self.dry_run = True
        self.statements = []

    def run(self, statements):
        self.statements.extend(statements)

    @property
    def cypher(self) -> str:
        return "\n".join(c for c, _ in self.statements)


def _sample_profile() -> MovieProfile:
    return MovieProfile(
        title="Inception",
        themes=[Theme(name="memory")],
        tropes=[Trope(name="Heist")],
        motifs=[VisualMotif(name="Spinning Top")],
        patterns=[Pattern(name="Dream Within a Dream")],
        characters=[CharacterProfile(name="Cobb", arc="redemption",
                                     arc_pattern="Redemption Arc")],
    )


def test_connect_returns_none_when_offline(settings):
    assert connect(settings) is None


def test_constraints_cover_all_required_keys():
    names = {name for name, _ in CONSTRAINTS}
    assert names == {
        "movie_title", "character_name_movie", "character_id", "theme_name",
        "trope_name", "pattern_name", "motif_name", "feedback_id",
    }


def test_create_constraints_emits_all(settings):
    client = CapturingClient(settings)
    client.create_constraints()
    assert len(client.statements) == len(CONSTRAINTS)
    assert "REQUIRE m.title IS UNIQUE" in client.cypher
    assert "REQUIRE (c.name, c.movie) IS UNIQUE" in client.cypher
    assert "REQUIRE c.id IS UNIQUE" in client.cypher
    assert "REQUIRE f.id IS UNIQUE" in client.cypher


def test_load_profile_emits_all_relationships(settings):
    client = CapturingClient(settings)
    client.load_profile(_sample_profile())
    cypher = client.cypher

    assert "MERGE (m:Movie {title: $title})" in cypher
    assert "[:HAS_THEME]" in cypher
    assert "[:USES_TROPE]" in cypher
    assert "[:HAS_MOTIF]" in cypher
    assert "[:CONTAINS_PATTERN]" in cypher
    assert "[:HAS_CHARACTER]" in cypher
    assert "[:HAS_ARC]" in cypher


def test_upsert_character_sets_stable_id(settings):
    client = CapturingClient(settings)
    client.upsert_character(CharacterProfile(name="Neo"), "The Matrix")
    params = client.statements[0][1]
    assert params["cid"] == "the-matrix-neo"
    assert "SET c.id = $cid" in client.cypher


def test_character_arc_pattern_is_merged_even_if_not_movie_level(settings):
    profile = MovieProfile(
        title="X",
        characters=[CharacterProfile(name="Y", arc_pattern="Solo Pattern")],
    )
    client = CapturingClient(settings)
    client.load_profile(profile)
    # The arc's pattern node must be created so HAS_ARC can attach to it.
    assert any("Solo Pattern" in str(params.values()) for _, params in client.statements)


@pytest.mark.parametrize("relation,token", [
    (PatternRelation.BROADER_THAN, "[:BROADER_THAN]"),
    (PatternRelation.VARIATION_OF, "[:VARIATION_OF]"),
    (PatternRelation.INVERTS, "[:INVERTS]"),
    (PatternRelation.SUBVERTS, "[:SUBVERTS]"),
])
def test_relate_patterns_emits_each_relation(settings, relation, token):
    client = CapturingClient(settings)
    client.relate_patterns("a", relation, "b")
    assert token in client.cypher


def test_upsert_pattern_sets_description_and_status(settings):
    client = CapturingClient(settings)
    client.upsert_pattern(Pattern(name="identity awakening", description="desc"), status="suggested")
    cypher, params = client.statements[0]
    assert "MERGE (p:Pattern {name: $name})" in cypher
    assert params["description"] == "desc"
    assert params["status"] == "suggested"


def test_store_feedback_is_keyed_by_feedback_id(settings):
    client = CapturingClient(settings)
    fb = UserFeedback(candidate_id="c1", decision=FeedbackDecision.APPROVE, reviewer="t")
    candidate = type("C", (), {
        "confidence": 0.6,
        "source_ref": NodeRef(label="Character", id="a", name="A"),
        "target_ref": NodeRef(label="Character", id="b", name="B"),
    })()
    client.store_feedback(fb, candidate)
    cypher, params = client.statements[0]
    assert "MERGE (f:Feedback {id: $fid})" in cypher
    assert params["fid"] == fb.id


def test_safe_ident_rejects_injection():
    assert _safe_ident("PARALLEL_ARC") == "PARALLEL_ARC"
    with pytest.raises(ValueError):
        _safe_ident("FOO]->() DETACH DELETE n //")


def test_relate_patterns_rejects_unknown_relation(settings):
    client = CapturingClient(settings)
    with pytest.raises(ValueError):
        client.relate_patterns("a", "DROP_TABLE", "b")
