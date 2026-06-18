"""Vector-similarity candidate generation."""

from __future__ import annotations

from src import review_queue
from src.generate_candidates import generate_candidates, vector_candidates
from src.schemas import MatchType, MovieProfile


def _profiles() -> list[MovieProfile]:
    return [
        MovieProfile(title="Heist A",
                     synopsis="a thief enters the dream world to steal secrets"),
        MovieProfile(title="Heist B",
                     synopsis="a thief enters the dream world to plant an idea"),
        MovieProfile(title="Kitchen",
                     synopsis="a chef cooks dinner in a busy restaurant kitchen"),
    ]


def test_vector_candidates_links_similar_pair_only(settings):
    matches = vector_candidates(_profiles(), settings)
    assert len(matches) == 1
    m = matches[0]
    assert m.match_type == MatchType.MOVIE_MOVIE
    assert m.relationship == "SIMILAR_TO"
    assert {m.source_ref.name, m.target_ref.name} == {"Heist A", "Heist B"}
    assert m.confidence >= settings.vector_similarity_threshold


def test_threshold_filters_matches(settings):
    settings.vector_similarity_threshold = 0.99  # almost nothing should pass
    assert vector_candidates(_profiles(), settings) == []


def test_generate_candidates_include_vector_enqueues_similar(settings):
    for p in _profiles():
        (settings.extracted_dir / f"{p.id}.json").write_text(
            p.model_dump_json(), encoding="utf-8")

    created = generate_candidates(settings, use_llm=False, include_vector=True)
    assert any(c.match_type == MatchType.MOVIE_MOVIE and c.relationship == "SIMILAR_TO"
               for c in created)
    assert review_queue.list_pending(settings)
