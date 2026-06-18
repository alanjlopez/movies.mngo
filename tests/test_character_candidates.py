"""Character-level candidate generation (shared arc patterns)."""

from __future__ import annotations

from src.generate_candidates import character_arc_candidates
from src.schemas import CharacterProfile, MatchType, MovieProfile


def _movie(title, char_name, pattern) -> MovieProfile:
    return MovieProfile(
        title=title,
        characters=[CharacterProfile(name=char_name, arc_pattern=pattern)],
    )


def test_links_characters_sharing_arc_pattern():
    profiles = [
        _movie("The Matrix", "Neo", "identity awakening through painful truth"),
        _movie("The Truman Show", "Truman Burbank", "identity awakening through painful truth"),
        _movie("Star Wars", "Luke Skywalker", "reluctant hero"),
    ]
    matches = character_arc_candidates(profiles)

    assert len(matches) == 1
    m = matches[0]
    assert m.match_type == MatchType.CHARACTER_CHARACTER
    assert m.relationship == "PARALLEL_ARC"
    assert {m.source_ref.name, m.target_ref.name} == {"Neo", "Truman Burbank"}
    assert m.source_ref.label == "Character"
    assert m.evidence == ["identity awakening through painful truth"]
    assert m.source_ref.id == "the-matrix-neo"


def test_no_self_links_within_a_movie():
    profile = MovieProfile(title="Ensemble", characters=[
        CharacterProfile(name="A", arc_pattern="growth through challenge"),
        CharacterProfile(name="B", arc_pattern="growth through challenge"),
    ])
    assert character_arc_candidates([profile]) == []


def test_characters_without_arc_pattern_are_ignored():
    profiles = [
        _movie("M1", "X", "identity awakening"),
        MovieProfile(title="M2", characters=[CharacterProfile(name="Y")]),
    ]
    assert character_arc_candidates(profiles) == []
