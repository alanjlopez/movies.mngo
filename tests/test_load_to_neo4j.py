"""Neo4J statement generation (offline, no database required)."""

from __future__ import annotations

from src.load_to_neo4j import CONSTRAINTS, Neo4jClient, connect
from src.schemas import CharacterProfile, MovieProfile, Pattern, Theme, Trope, VisualMotif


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
        "movie_title", "character_name_movie", "theme_name",
        "trope_name", "pattern_name", "motif_name",
    }


def test_create_constraints_emits_six(settings):
    client = CapturingClient(settings)
    client.create_constraints()
    assert len(client.statements) == 6
    assert "REQUIRE m.title IS UNIQUE" in client.cypher
    assert "REQUIRE (c.name, c.movie) IS UNIQUE" in client.cypher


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


def test_character_arc_pattern_is_merged_even_if_not_movie_level(settings):
    profile = MovieProfile(
        title="X",
        characters=[CharacterProfile(name="Y", arc_pattern="Solo Pattern")],
    )
    client = CapturingClient(settings)
    client.load_profile(profile)
    # The arc's pattern node must be created so HAS_ARC can attach to it.
    assert any("Solo Pattern" in str(params.values()) for _, params in client.statements)
