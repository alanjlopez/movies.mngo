"""Read-only helpers over the graph.

When Neo4J is configured, queries run against it. When it isn't, the same
helpers fall back to reading the extracted JSON files in ``data/extracted`` so
the rest of the prototype keeps working offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from .config import Settings, get_settings
from .schemas import MovieProfile


def _iter_extracted(settings: Settings) -> Iterator[MovieProfile]:
    for path in sorted(settings.extracted_dir.glob("*.json")):
        try:
            yield MovieProfile.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - skip malformed files
            continue


class GraphQuery:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.offline = not self.settings.has_neo4j()
        self._driver = None
        if not self.offline:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()

    def __enter__(self) -> "GraphQuery":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- queries ---------------------------------------------------------
    def list_movies(self) -> list[dict[str, Any]]:
        if self.offline:
            return [{"id": m.id, "title": m.title, "year": m.year} for m in _iter_extracted(self.settings)]
        with self._driver.session() as s:
            rows = s.run("MATCH (m:Movie) RETURN m.id AS id, m.title AS title, m.year AS year ORDER BY title")
            return [dict(r) for r in rows]

    def get_movie(self, title: str) -> dict[str, Any] | None:
        for movie in self.list_movies():
            if movie["title"] and movie["title"].lower() == title.lower():
                return movie
        return None

    def shared_themes(self, movie_a: str, movie_b: str) -> list[str]:
        if self.offline:
            by_title = {m.title: m for m in _iter_extracted(self.settings)}
            a, b = by_title.get(movie_a), by_title.get(movie_b)
            if not a or not b:
                return []
            a_themes = {t.id for t in a.themes}
            return sorted(t.name for t in b.themes if t.id in a_themes)
        with self._driver.session() as s:
            rows = s.run(
                "MATCH (a:Movie {title:$a})-[:EXPLORES_THEME]->(t:Theme)<-[:EXPLORES_THEME]-(b:Movie {title:$b}) "
                "RETURN t.name AS name ORDER BY name",
                a=movie_a, b=movie_b,
            )
            return [r["name"] for r in rows]

    def graph_stats(self) -> dict[str, int]:
        if self.offline:
            movies = list(_iter_extracted(self.settings))
            return {
                "Movie": len(movies),
                "Character": sum(len(m.characters) for m in movies),
                "Theme": len({t.id for m in movies for t in m.themes}),
                "Trope": len({t.id for m in movies for t in m.tropes}),
                "VisualMotif": len({t.id for m in movies for t in m.motifs}),
                "Scene": sum(len(m.scenes) for m in movies),
                "Pattern": len({t.id for m in movies for t in m.patterns}),
            }
        stats: dict[str, int] = {}
        with self._driver.session() as s:
            for label in ("Movie", "Character", "Theme", "Trope", "VisualMotif", "Scene", "Pattern"):
                stats[label] = s.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
        return stats


def main() -> int:
    with GraphQuery() as q:
        print("Source:", "extracted files (offline)" if q.offline else q.settings.neo4j_uri)
        print("Stats:", q.graph_stats())
        movies = q.list_movies()
        print(f"Movies ({len(movies)}):")
        for m in movies:
            print(f"  - {m['title']} ({m.get('year')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
