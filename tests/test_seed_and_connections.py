"""Seed corpus loading and the what-connects query (offline)."""

from __future__ import annotations

from src.query_graph import GraphQuery
from src.seed_graph import load_seed_patterns, load_seed_profiles, seed_graph


def test_seed_patterns_load_with_all_relation_types():
    patterns, relations = load_seed_patterns()
    names = {p.name for p in patterns}
    assert "identity awakening through painful truth" in names
    assert {rel.value for _, rel, _ in relations} == {
        "VARIATION_OF", "BROADER_THAN", "INVERTS", "SUBVERTS"}


def test_seed_profiles_validate():
    profiles = load_seed_profiles()
    titles = {p.title for p in profiles}
    assert titles == {
        "The Matrix", "The Truman Show", "Spider-Man: Into the Spider-Verse",
        "Star Wars", "Blade Runner 2049",
    }


def test_seed_graph_populates_extracted_store(settings):
    counts = seed_graph(settings)
    assert counts == {"movies": 5, "patterns": 7, "relations": 5}
    assert len(list(settings.extracted_dir.glob("*.json"))) == 5


def test_what_connects_neo_and_truman(settings):
    seed_graph(settings)
    result = GraphQuery(settings).what_connects("Neo", "Truman Burbank")
    assert result["shared_patterns"]
    assert result["shared_patterns"][0]["name"] == "identity awakening through painful truth"
    explanation = result["explanation"].lower()
    assert "constructed" in explanation and "painful truth" in explanation


def test_what_connects_unrelated_returns_no_pattern(settings):
    seed_graph(settings)
    result = GraphQuery(settings).what_connects("Neo", "Luke Skywalker")
    assert result["shared_patterns"] == []
    assert "No shared narrative pattern" in result["explanation"]
