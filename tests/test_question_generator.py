"""Classification question generation and answer -> feedback mapping."""

from __future__ import annotations

import src.question_generator as qg
from src.question_generator import (
    feedback_from_answers,
    generate_questions,
    template_questions,
)
from src.schemas import CandidateMatch, FeedbackDecision, MatchType, NodeRef


def _candidate(rel="PARALLEL_ARC") -> CandidateMatch:
    return CandidateMatch(
        match_type=MatchType.CHARACTER_CHARACTER,
        source_ref=NodeRef(label="Character", id="a", name="Neo"),
        target_ref=NodeRef(label="Character", id="b", name="Truman Burbank"),
        relationship=rel,
        evidence=["identity awakening through painful truth"],
    )


def test_template_questions_cover_five_ids():
    ids = {q.id for q in template_questions(_candidate())}
    assert ids == {"strongest_pattern", "scope", "label", "relation_kind", "explanation"}


def test_template_label_options_lead_with_prediction():
    label_q = next(q for q in template_questions(_candidate()) if q.id == "label")
    assert label_q.options[0] == "PARALLEL_ARC"


def test_generate_questions_uses_templates_offline(settings):
    questions = generate_questions(_candidate(), settings)
    assert any(q.id == "relation_kind" for q in questions)


def test_generate_questions_falls_back_on_bad_llm(settings, monkeypatch):
    # Pretend an LLM is configured but returns garbage; we must fall back.
    monkeypatch.setattr(type(settings), "has_llm", lambda self: True)

    class BadClient:
        name = "bad"
        def complete(self, system, user):
            return "not json"

    monkeypatch.setattr(qg, "get_llm_client", lambda s=None: BadClient())
    questions = generate_questions(_candidate(), settings)
    assert {q.id for q in questions} == {"strongest_pattern", "scope", "label", "relation_kind", "explanation"}


def test_feedback_from_answers_maps_fields():
    cand = _candidate()
    answers = {
        "strongest_pattern": "identity awakening through painful truth",
        "scope": "accurate",
        "label": "PARALLEL_ARC",
        "relation_kind": "parallel",
        "explanation": "Both awaken to a constructed world.",
    }
    fb = feedback_from_answers(cand, FeedbackDecision.APPROVE, answers, reviewer="t")
    assert fb.decision == FeedbackDecision.APPROVE
    assert fb.suggested_pattern == "identity awakening through painful truth"
    assert fb.suggested_label == "parallel"
    assert fb.explanation.startswith("Both awaken")
    assert fb.reviewer == "t"


def test_feedback_wrong_label_sets_corrected_relationship():
    cand = _candidate(rel="SIMILAR_TO")
    answers = {"label": "PARALLEL_ARC", "relation_kind": "none", "strongest_pattern": "other / none"}
    fb = feedback_from_answers(cand, FeedbackDecision.WRONG_LABEL, answers)
    assert fb.corrected_relationship == "PARALLEL_ARC"
    assert fb.suggested_pattern is None
    assert fb.suggested_label is None
