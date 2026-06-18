"""Review queue + feedback application + candidate generation."""

from __future__ import annotations

from src import review_queue
from src.apply_feedback import apply_feedback
from src.generate_candidates import generate_candidates, heuristic_candidates
from src.schemas import (
    CandidateMatch,
    FeedbackDecision,
    MatchStatus,
    MatchType,
    MovieProfile,
    NodeRef,
    Theme,
    UserFeedback,
)


def _candidate(rel="SHARES_THEME") -> CandidateMatch:
    return CandidateMatch(
        match_type=MatchType.THEME_SHARED,
        source_ref=NodeRef(label="Movie", id="a", name="A"),
        target_ref=NodeRef(label="Movie", id="b", name="B"),
        relationship=rel,
    )


# -- review queue --------------------------------------------------------

def test_add_candidates_dedups(settings):
    c = _candidate()
    assert review_queue.add_candidates([c], settings) == 1
    assert review_queue.add_candidates([c], settings) == 0  # same id, skipped
    assert len(review_queue.load_all(settings)) == 1


def test_set_status(settings):
    c = _candidate()
    review_queue.add_candidates([c], settings)
    assert review_queue.set_status(c.id, MatchStatus.REJECTED, settings)
    assert review_queue.get(c.id, settings).status == MatchStatus.REJECTED
    assert review_queue.list_pending(settings) == []


# -- feedback ------------------------------------------------------------

def test_apply_feedback_approve(settings):
    c = _candidate()
    review_queue.add_candidates([c], settings)
    apply_feedback(UserFeedback(candidate_id=c.id, decision=FeedbackDecision.APPROVE), settings)

    assert review_queue.get(c.id, settings).status == MatchStatus.APPROVED
    assert list(settings.approved_dir.glob("*.json"))  # keyed by feedback id
    assert settings.feedback_log_path.read_text(encoding="utf-8").strip()


def test_apply_feedback_reject_goes_to_learning_data(settings):
    c = _candidate()
    review_queue.add_candidates([c], settings)
    apply_feedback(UserFeedback(candidate_id=c.id, decision=FeedbackDecision.REJECT), settings)

    assert review_queue.get(c.id, settings).status == MatchStatus.REJECTED
    assert list(settings.feedback_dir.glob("*.json"))
    assert not list(settings.approved_dir.glob("*.json"))


def test_apply_feedback_correct_overrides_relationship(settings):
    c = _candidate(rel="SHARES_THEME")
    review_queue.add_candidates([c], settings)
    apply_feedback(
        UserFeedback(candidate_id=c.id, decision=FeedbackDecision.CORRECT,
                     corrected_relationship="PARALLELS"),
        settings,
    )
    assert review_queue.get(c.id, settings).status == MatchStatus.CORRECTED


def test_feedback_is_append_only(settings):
    # Two reviews of the same candidate must both be retained (unique ids).
    c = _candidate()
    review_queue.add_candidates([c], settings)
    apply_feedback(UserFeedback(candidate_id=c.id, decision=FeedbackDecision.TOO_BROAD), settings)
    apply_feedback(UserFeedback(candidate_id=c.id, decision=FeedbackDecision.REJECT), settings)

    assert len(list(settings.feedback_dir.glob("*.json"))) == 2
    assert len(settings.feedback_log_path.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_partly_accurate_sets_needs_revision(settings):
    c = _candidate()
    review_queue.add_candidates([c], settings)
    apply_feedback(
        UserFeedback(candidate_id=c.id, decision=FeedbackDecision.PARTLY_ACCURATE,
                     suggested_pattern="identity awakening"),
        settings,
    )
    assert review_queue.get(c.id, settings).status == MatchStatus.NEEDS_REVISION


# -- candidate generation -----------------------------------------------

def test_heuristic_finds_shared_theme():
    a = MovieProfile(title="A", themes=[Theme(name="identity"), Theme(name="memory")])
    b = MovieProfile(title="B", themes=[Theme(name="identity")])
    matches = heuristic_candidates(a, b)
    theme_matches = [m for m in matches if m.match_type == MatchType.THEME_SHARED]
    assert len(theme_matches) == 1
    assert "identity" in theme_matches[0].rationale


def test_generate_candidates_from_extracted_files(settings):
    for title, theme in [("A", "identity"), ("B", "identity")]:
        p = MovieProfile(title=title, themes=[Theme(name=theme)])
        (settings.extracted_dir / f"{title.lower()}.json").write_text(
            p.model_dump_json(), encoding="utf-8")

    created = generate_candidates(settings, use_llm=False)
    assert any(m.match_type == MatchType.THEME_SHARED for m in created)
    assert review_queue.list_pending(settings)
