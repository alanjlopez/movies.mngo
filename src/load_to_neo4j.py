"""Neo4J setup and loading.

This module owns everything that touches the graph:

* ``connect`` — open a driver (or ``None`` when Neo4J is not configured).
* ``Neo4jClient`` — constraint creation, node upserts, and relationship
  creation, all of which fall back to printing dry-run Cypher when offline.
* ``load_profile`` — orchestrate a full :class:`MovieProfile` into the graph.

Graph model
-----------
Nodes (with uniqueness constraints):
    (:Movie {title})              title unique
    (:Character {name, movie})    (name, movie) unique
    (:Theme {name})               name unique
    (:Trope {name})               name unique
    (:Pattern {name})             name unique
    (:VisualMotif {name})         name unique

Relationships:
    (Movie)-[:HAS_THEME]->(Theme)
    (Movie)-[:USES_TROPE]->(Trope)
    (Movie)-[:HAS_CHARACTER]->(Character)
    (Movie)-[:CONTAINS_PATTERN]->(Pattern)
    (Movie)-[:HAS_MOTIF]->(VisualMotif)
    (Character)-[:HAS_ARC]->(Pattern)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

from .config import Settings, get_settings
from .schemas import (
    CharacterProfile,
    MovieProfile,
    Pattern,
    PatternRelation,
    UserFeedback,
    character_id,
)

Statement = tuple[str, dict[str, Any]]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _safe_ident(value: str) -> str:
    """Validate a Cypher label/relationship type before interpolating it.

    Node properties are always parameterized; labels and relationship types
    cannot be, so anything interpolated into the query must be a plain
    identifier. This blocks injection from candidate/feedback strings.
    """
    if not _IDENT_RE.match(value or ""):
        raise ValueError(f"Unsafe Cypher identifier: {value!r}")
    return value


# Uniqueness constraints: (constraint name, body after CREATE CONSTRAINT ... IF NOT EXISTS).
CONSTRAINTS: list[tuple[str, str]] = [
    ("movie_title", "FOR (m:Movie) REQUIRE m.title IS UNIQUE"),
    ("character_name_movie", "FOR (c:Character) REQUIRE (c.name, c.movie) IS UNIQUE"),
    ("character_id", "FOR (c:Character) REQUIRE c.id IS UNIQUE"),
    ("theme_name", "FOR (t:Theme) REQUIRE t.name IS UNIQUE"),
    ("trope_name", "FOR (t:Trope) REQUIRE t.name IS UNIQUE"),
    ("pattern_name", "FOR (p:Pattern) REQUIRE p.name IS UNIQUE"),
    ("motif_name", "FOR (v:VisualMotif) REQUIRE v.name IS UNIQUE"),
    ("feedback_id", "FOR (f:Feedback) REQUIRE f.id IS UNIQUE"),
]


def connect(settings: Settings | None = None):
    """Open a Neo4J driver, or return ``None`` when Neo4J is not configured.

    Returning ``None`` is the signal for callers (and ``Neo4jClient``) to run
    in dry-run mode instead of failing.
    """
    settings = settings or get_settings()
    if not settings.has_neo4j():
        return None
    from neo4j import GraphDatabase  # optional dependency

    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )


class Neo4jClient:
    """Executes graph writes, or prints the Cypher it *would* run when offline."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._driver = None
        self.dry_run = not self.settings.has_neo4j()

    # -- lifecycle -------------------------------------------------------
    def __enter__(self) -> "Neo4jClient":
        if not self.dry_run:
            self._driver = connect(self.settings)
        return self

    def __exit__(self, *exc) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def run(self, statements: list[Statement]) -> None:
        if self.dry_run:
            print("# Neo4J not configured — dry run. Cypher that would execute:")
            for cypher, params in statements:
                print(f"  {cypher}  -- {json.dumps(params)}")
            return
        with self._driver.session() as session:
            for cypher, params in statements:
                session.run(cypher, **params)

    # -- setup -----------------------------------------------------------
    def create_constraints(self) -> None:
        self.run([
            (f"CREATE CONSTRAINT {name} IF NOT EXISTS {body}", {})
            for name, body in CONSTRAINTS
        ])

    # -- node upserts ----------------------------------------------------
    def upsert_movie(self, movie: MovieProfile) -> None:
        self.run([(
            "MERGE (m:Movie {title: $title}) "
            "SET m.id = $id, m.year = $year, m.summary = $summary, "
            "m.logline = $logline, m.genres = $genres, m.directors = $directors",
            {
                "title": movie.title, "id": movie.id, "year": movie.year,
                "summary": movie.synopsis, "logline": movie.logline,
                "genres": movie.genres, "directors": movie.directors,
            },
        )])

    def upsert_character(self, character: CharacterProfile, movie_title: str) -> None:
        self.run([(
            "MERGE (c:Character {name: $name, movie: $movie}) "
            "SET c.id = $cid, c.role = $role, c.description = $description, c.arc = $arc",
            {
                "name": character.name, "movie": movie_title,
                "cid": character_id(movie_title, character.name),
                "role": character.role.value, "description": character.description,
                "arc": character.arc,
            },
        )])

    def _merge_named(self, label: str, name: str) -> None:
        self.run([(f"MERGE (n:{label} {{name: $name}})", {"name": name})])

    def merge_theme(self, name: str) -> None:
        self._merge_named("Theme", name)

    def merge_trope(self, name: str) -> None:
        self._merge_named("Trope", name)

    def merge_pattern(self, name: str) -> None:
        self._merge_named("Pattern", name)

    def merge_motif(self, name: str) -> None:
        self._merge_named("VisualMotif", name)

    def upsert_pattern(self, pattern: Pattern, status: str = "canonical") -> None:
        """Create/update a Pattern node with its description and type."""
        self.run([(
            "MERGE (p:Pattern {name: $name}) "
            "SET p.description = $description, p.pattern_type = $ptype, p.status = $status",
            {
                "name": pattern.name, "description": pattern.description,
                "ptype": pattern.pattern_type.value, "status": status,
            },
        )])

    # -- relationships ---------------------------------------------------
    def link_movie_theme(self, movie_title: str, theme_name: str) -> None:
        self.run([(
            "MATCH (m:Movie {title: $mt}) MATCH (t:Theme {name: $tn}) "
            "MERGE (m)-[:HAS_THEME]->(t)",
            {"mt": movie_title, "tn": theme_name},
        )])

    def link_movie_trope(self, movie_title: str, trope_name: str) -> None:
        self.run([(
            "MATCH (m:Movie {title: $mt}) MATCH (t:Trope {name: $tn}) "
            "MERGE (m)-[:USES_TROPE]->(t)",
            {"mt": movie_title, "tn": trope_name},
        )])

    def link_movie_character(self, movie_title: str, character_name: str) -> None:
        self.run([(
            "MATCH (m:Movie {title: $mt}) MATCH (c:Character {name: $cn, movie: $mt}) "
            "MERGE (m)-[:HAS_CHARACTER]->(c)",
            {"mt": movie_title, "cn": character_name},
        )])

    def link_movie_motif(self, movie_title: str, motif_name: str) -> None:
        self.run([(
            "MATCH (m:Movie {title: $mt}) MATCH (v:VisualMotif {name: $vn}) "
            "MERGE (m)-[:HAS_MOTIF]->(v)",
            {"mt": movie_title, "vn": motif_name},
        )])

    def link_movie_pattern(self, movie_title: str, pattern_name: str) -> None:
        self.run([(
            "MATCH (m:Movie {title: $mt}) MATCH (p:Pattern {name: $pn}) "
            "MERGE (m)-[:CONTAINS_PATTERN]->(p)",
            {"mt": movie_title, "pn": pattern_name},
        )])

    def link_character_arc(self, character_name: str, movie_title: str, pattern_name: str) -> None:
        self.run([(
            "MATCH (c:Character {name: $cn, movie: $mt}) MATCH (p:Pattern {name: $pn}) "
            "MERGE (c)-[:HAS_ARC]->(p)",
            {"cn": character_name, "mt": movie_title, "pn": pattern_name},
        )])

    def relate_patterns(self, source_name: str, relation: PatternRelation, target_name: str) -> None:
        """Create a Pattern->Pattern relationship (BROADER_THAN/VARIATION_OF/...)."""
        rel = _safe_ident(PatternRelation(relation).value)  # whitelisted by the enum
        self.run([(
            f"MATCH (a:Pattern {{name: $a}}) MATCH (b:Pattern {{name: $b}}) "
            f"MERGE (a)-[:{rel}]->(b)",
            {"a": source_name, "b": target_name},
        )])

    # -- feedback (append-only) -----------------------------------------
    def store_feedback(self, feedback: UserFeedback, candidate) -> None:
        """Persist a reviewer decision as an append-only :Feedback node."""
        self.run([(
            "MERGE (f:Feedback {id: $fid}) "
            "SET f.candidate_id = $cid, f.decision = $decision, f.explanation = $explanation, "
            "f.confidence = $confidence, f.reviewer = $reviewer, f.created_at = $created_at, "
            "f.source_id = $source_id, f.target_id = $target_id",
            {
                "fid": feedback.id, "cid": feedback.candidate_id,
                "decision": feedback.decision.value,
                "explanation": feedback.explanation or feedback.notes,
                "confidence": candidate.confidence, "reviewer": feedback.reviewer,
                "created_at": feedback.created_at.isoformat(),
                "source_id": candidate.source_ref.id, "target_id": candidate.target_ref.id,
            },
        )])

    # -- orchestration ---------------------------------------------------
    def load_profile(self, profile: MovieProfile) -> None:
        """Write a whole movie profile: nodes first, then relationships."""
        title = profile.title or profile.name
        self.upsert_movie(profile)

        for theme in profile.themes:
            self.merge_theme(theme.name)
            self.link_movie_theme(title, theme.name)

        for trope in profile.tropes:
            self.merge_trope(trope.name)
            self.link_movie_trope(title, trope.name)

        for motif in profile.motifs:
            self.merge_motif(motif.name)
            self.link_movie_motif(title, motif.name)

        for pattern in profile.patterns:
            self.merge_pattern(pattern.name)
            self.link_movie_pattern(title, pattern.name)

        for character in profile.characters:
            self.upsert_character(character, title)
            self.link_movie_character(title, character.name)
            if character.arc_pattern:
                # Ensure the arc's pattern exists even if not listed at movie level.
                self.merge_pattern(character.arc_pattern)
                self.link_movie_pattern(title, character.arc_pattern)
                self.link_character_arc(character.name, title, character.arc_pattern)


# Backwards-compatible alias (promote_matches / streamlit use this name).
Neo4jLoader = Neo4jClient


def setup_constraints(settings: Settings | None = None) -> None:
    """Create all uniqueness constraints (idempotent)."""
    settings = settings or get_settings()
    with Neo4jClient(settings) as client:
        client.create_constraints()
    where = "dry-run output" if not settings.has_neo4j() else settings.neo4j_uri
    print(f"Ensured {len(CONSTRAINTS)} constraint(s) ({where}).")


def load_profile_file(path: str | Path, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    profile = MovieProfile.model_validate_json(Path(path).read_text(encoding="utf-8"))
    with Neo4jClient(settings) as client:
        if not client.dry_run:
            client.create_constraints()
        client.load_profile(profile)
    where = "dry-run output" if not settings.has_neo4j() else settings.neo4j_uri
    print(f"Loaded '{profile.title}' ({where})")


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    settings = get_settings()

    if "--setup" in argv:
        argv.remove("--setup")
        setup_constraints(settings)
        if not argv:
            return 0

    paths = argv or [str(p) for p in sorted(settings.extracted_dir.glob("*.json"))]
    if not paths:
        print("No approved profiles in data/extracted to load. "
              "Approve a pending extraction first (src.approve_extraction).")
        return 1
    for path in paths:
        load_profile_file(path, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
