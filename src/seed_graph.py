"""Load the v1.0 seed corpus into the trusted store and Neo4J.

The seed corpus (``data/seed/``) is **human-authored** canonical knowledge:
five movie profiles and a set of narrative patterns with inter-relationships.
Because it is authored (not AI-generated), loading it directly is consistent
with the rule that AI claims must be reviewed before entering the graph.

This script:
1. copies the five authored profiles into ``data/extracted`` (the trusted store
   that ``load_to_neo4j`` and ``generate_candidates`` read), and
2. loads the patterns (``upsert_pattern`` + ``relate_patterns``) and each movie
   profile into Neo4J (or prints dry-run Cypher when offline).

CLI: ``python -m src.seed_graph``
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import ROOT_DIR, Settings, get_settings
from .load_to_neo4j import Neo4jClient
from .schemas import MovieProfile, Pattern, PatternRelation, slugify

SEED_DIR = ROOT_DIR / "data" / "seed"

SEED_MOVIES = [
    "the-matrix",
    "the-truman-show",
    "spider-man-into-the-spider-verse",
    "star-wars",
    "blade-runner-2049",
]


def load_seed_patterns(path: Path | None = None) -> tuple[list[Pattern], list[tuple[str, PatternRelation, str]]]:
    path = path or (SEED_DIR / "patterns.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    patterns = [Pattern.model_validate(p) for p in data.get("patterns", [])]
    relations = [
        (r["source"], PatternRelation(r["relation"]), r["target"])
        for r in data.get("relations", [])
    ]
    return patterns, relations


def load_seed_profiles(seed_dir: Path | None = None) -> list[MovieProfile]:
    seed_dir = seed_dir or SEED_DIR
    profiles = []
    for slug in SEED_MOVIES:
        path = seed_dir / f"{slug}.json"
        profiles.append(MovieProfile.model_validate_json(path.read_text(encoding="utf-8")))
    return profiles


def copy_profiles_to_extracted(profiles: list[MovieProfile], settings: Settings) -> list[Path]:
    """Place authored profiles into the trusted store so offline queries work."""
    out: list[Path] = []
    for profile in profiles:
        dest = settings.extracted_dir / f"{slugify(profile.title or profile.name)}.json"
        dest.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        out.append(dest)
    return out


def seed_graph(settings: Settings | None = None) -> dict[str, int]:
    settings = settings or get_settings()
    patterns, relations = load_seed_patterns()
    profiles = load_seed_profiles()

    copy_profiles_to_extracted(profiles, settings)

    with Neo4jClient(settings) as client:
        if not client.dry_run:
            client.create_constraints()
        for pattern in patterns:
            client.upsert_pattern(pattern)
        for source, relation, target in relations:
            client.relate_patterns(source, relation, target)
        for profile in profiles:
            client.load_profile(profile)

    where = "dry-run output" if not settings.has_neo4j() else settings.neo4j_uri
    counts = {"movies": len(profiles), "patterns": len(patterns), "relations": len(relations)}
    print(f"Seeded {counts['movies']} movies, {counts['patterns']} patterns, "
          f"{counts['relations']} pattern relations ({where}).")
    return counts


if __name__ == "__main__":
    seed_graph()
