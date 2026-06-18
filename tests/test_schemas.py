"""Schema behavior: id derivation, title/name syncing, enums, defaults."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas import (
    CandidateMatch,
    CharacterProfile,
    CharacterRole,
    FeedbackDecision,
    MatchStatus,
    MatchType,
    MovieProfile,
    NodeRef,
    PatternRelation,
    Theme,
    UserFeedback,
    character_id,
    slugify,
)


@pytest.mark.parametrize("text,expected", [
    ("The Matrix", "the-matrix"),
    ("  Spaced  Out  ", "spaced-out"),
    ("Amélie!! (2001)", "am-lie-2001"),
    ("", "unknown"),
])
def test_slugify(text, expected):
    assert slugify(text) == expected


def test_identified_model_derives_id():
    theme = Theme(name="Identity")
    assert theme.id == "identity"


def test_movie_profile_syncs_name_from_title():
    # A real LLM returns `title` but not `name`; name must be filled and not required.
    profile = MovieProfile.model_validate({"title": "Blade Runner", "year": 1982})
    assert profile.name == "Blade Runner"
    assert profile.title == "Blade Runner"
    assert profile.id == "blade-runner"


def test_movie_profile_syncs_title_from_name():
    profile = MovieProfile(name="Arrival")
    assert profile.title == "Arrival"


def test_movie_profile_rejects_bad_year():
    with pytest.raises(ValidationError):
        MovieProfile.model_validate({"title": "X", "year": "nineteen"})


def test_extra_keys_are_ignored():
    # LLM output with stray keys should still validate.
    profile = MovieProfile.model_validate({"title": "X", "surprise": "ignored"})
    assert not hasattr(profile, "surprise")


def test_character_defaults():
    char = CharacterProfile(name="Neo")
    assert char.role == CharacterRole.UNKNOWN
    assert char.arc_pattern is None


def test_candidate_match_autogenerates_id():
    cm = CandidateMatch(
        match_type=MatchType.THEME_SHARED,
        source_ref=NodeRef(label="Movie", id="inception", name="Inception"),
        target_ref=NodeRef(label="Movie", id="the-matrix", name="The Matrix"),
        relationship="SHARES_THEME",
    )
    assert cm.id == "theme-shared-inception-shares-theme-the-matrix"
    assert cm.status == MatchStatus.PENDING
    assert 0.0 <= cm.confidence <= 1.0
    assert cm.evidence == []


def test_candidate_match_evidence():
    cm = CandidateMatch(
        match_type=MatchType.CHARACTER_CHARACTER,
        source_ref=NodeRef(label="Character", id="a", name="A"),
        target_ref=NodeRef(label="Character", id="b", name="B"),
        relationship="PARALLEL_ARC",
        evidence=["identity awakening"],
    )
    assert cm.evidence == ["identity awakening"]


def test_user_feedback_id_is_unique():
    a = UserFeedback(candidate_id="x", decision=FeedbackDecision.APPROVE)
    b = UserFeedback(candidate_id="x", decision=FeedbackDecision.APPROVE)
    assert a.id != b.id  # append-only key


def test_new_feedback_decisions_exist():
    for name in ("PARTLY_ACCURATE", "TOO_BROAD", "TOO_SPECIFIC", "WRONG_LABEL", "BETTER_EXPLANATION"):
        assert hasattr(FeedbackDecision, name)


def test_pattern_relation_values():
    assert {r.value for r in PatternRelation} == {"BROADER_THAN", "VARIATION_OF", "INVERTS", "SUBVERTS"}


def test_character_id_is_stable_and_scoped():
    assert character_id("The Matrix", "Neo") == "the-matrix-neo"
    assert character_id("Blade Runner 2049", "K") != character_id("The Matrix", "K")
