"""Load MovieProfiles into Neo4J (or print dry-run Cypher when offline)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .schemas import MovieProfile

# (collection attribute, node label, relationship from Movie -> node)
_CHILD_SPECS = [
    ("themes", "Theme", "EXPLORES_THEME"),
    ("tropes", "Trope", "USES_TROPE"),
    ("motifs", "VisualMotif", "HAS_MOTIF"),
    ("scenes", "Scene", "HAS_SCENE"),
    ("patterns", "Pattern", "FOLLOWS_PATTERN"),
]


def build_statements(profile: MovieProfile) -> list[tuple[str, dict[str, Any]]]:
    """Return idempotent (cypher, params) MERGE statements for one profile."""
    statements: list[tuple[str, dict[str, Any]]] = []

    statements.append((
        "MERGE (m:Movie {id: $id}) "
        "SET m.title = $title, m.year = $year, m.logline = $logline, "
        "m.genres = $genres, m.directors = $directors",
        {
            "id": profile.id, "title": profile.title, "year": profile.year,
            "logline": profile.logline, "genres": profile.genres,
            "directors": profile.directors,
        },
    ))

    for char in profile.characters:
        statements.append((
            "MERGE (c:Character {id: $cid}) SET c.name = $name, c.role = $role, c.description = $desc "
            "WITH c MATCH (m:Movie {id: $mid}) MERGE (m)-[:HAS_CHARACTER]->(c)",
            {"cid": f"{profile.id}:{char.id}", "name": char.name,
             "role": char.role.value, "desc": char.description, "mid": profile.id},
        ))

    for attr, label, rel in _CHILD_SPECS:
        for item in getattr(profile, attr):
            statements.append((
                f"MERGE (n:{label} {{id: $nid}}) SET n.name = $name "
                f"WITH n MATCH (m:Movie {{id: $mid}}) MERGE (m)-[:{rel}]->(n)",
                {"nid": item.id, "name": item.name, "mid": profile.id},
            ))
    return statements


class Neo4jLoader:
    """Context manager that writes to Neo4J, or prints Cypher in dry-run mode."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.dry_run = not self.settings.has_neo4j()
        self._driver = None

    def __enter__(self) -> "Neo4jLoader":
        if not self.dry_run:
            from neo4j import GraphDatabase  # optional dependency

            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )
        return self

    def __exit__(self, *exc) -> None:
        if self._driver is not None:
            self._driver.close()

    def run(self, statements: list[tuple[str, dict[str, Any]]]) -> None:
        if self.dry_run:
            print("# Neo4J not configured — dry run. Cypher that would execute:")
            for cypher, params in statements:
                print(f"  {cypher}  -- {json.dumps(params)}")
            return
        with self._driver.session() as session:
            for cypher, params in statements:
                session.run(cypher, **params)

    def load_profile(self, profile: MovieProfile) -> None:
        self.run(build_statements(profile))


def load_profile_file(path: str | Path, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    profile = MovieProfile.model_validate_json(Path(path).read_text(encoding="utf-8"))
    with Neo4jLoader(settings) as loader:
        loader.load_profile(profile)
    where = "dry-run output" if not settings.has_neo4j() else settings.neo4j_uri
    print(f"Loaded '{profile.title}' ({where})")


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    settings = get_settings()
    paths = argv or [str(p) for p in sorted(settings.extracted_dir.glob("*.json"))]
    if not paths:
        print("No extracted profiles to load. Run extract_movie first.")
        return 1
    for path in paths:
        load_profile_file(path, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
