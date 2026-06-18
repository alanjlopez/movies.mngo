"""Record reviewer decisions on candidate matches.

Effects of applying a :class:`UserFeedback`:

* the candidate's status in the review queue is updated per the decision;
* the feedback is appended (never overwritten) to ``logs/feedback_log.jsonl``
  and stored as an append-only :Feedback node in Neo4J;
* approved candidates are written to ``data/approved/`` (ready to promote),
  everything else to ``data/feedback/`` (learning data / negative examples),
  keyed by the unique feedback id so repeated reviews are all retained;
* "partly accurate" feedback with a suggested pattern creates a suggested
  :Pattern node (a node only — never a trusted edge without approval).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from . import review_queue
from .config import Settings, get_settings
from .load_to_neo4j import Neo4jClient
from .schemas import (
    CandidateMatch,
    FeedbackDecision,
    MatchStatus,
    Pattern,
    UserFeedback,
)

_DECISION_TO_STATUS = {
    FeedbackDecision.APPROVE: MatchStatus.APPROVED,
    FeedbackDecision.REJECT: MatchStatus.REJECTED,
    FeedbackDecision.CORRECT: MatchStatus.CORRECTED,
    FeedbackDecision.WRONG_LABEL: MatchStatus.CORRECTED,
    FeedbackDecision.PARTLY_ACCURATE: MatchStatus.NEEDS_REVISION,
    FeedbackDecision.TOO_BROAD: MatchStatus.NEEDS_REVISION,
    FeedbackDecision.TOO_SPECIFIC: MatchStatus.NEEDS_REVISION,
    FeedbackDecision.BETTER_EXPLANATION: MatchStatus.PENDING,  # stays reviewable
}


def apply_feedback(feedback: UserFeedback, settings: Settings | None = None) -> CandidateMatch:
    settings = settings or get_settings()
    candidate = review_queue.get(feedback.candidate_id, settings)
    if candidate is None:
        raise KeyError(f"No candidate with id '{feedback.candidate_id}' in the review queue.")

    status = _DECISION_TO_STATUS[feedback.decision]
    review_queue.set_status(candidate.id, status, settings)
    candidate.status = status

    # Apply inline edits so a later promotion reflects the reviewer.
    if feedback.decision in (FeedbackDecision.CORRECT, FeedbackDecision.WRONG_LABEL):
        if feedback.corrected_relationship:
            candidate.relationship = feedback.corrected_relationship
        if feedback.corrected_target:
            candidate.target_ref = feedback.corrected_target
    if feedback.decision == FeedbackDecision.BETTER_EXPLANATION and feedback.explanation:
        candidate.rationale = feedback.explanation

    _log_feedback(settings, feedback)
    _persist_candidate(settings, candidate, feedback)
    _store_in_neo4j(settings, candidate, feedback)
    return candidate


def _log_feedback(settings: Settings, feedback: UserFeedback) -> None:
    record = feedback.model_dump(mode="json")
    record["logged_at"] = datetime.now(timezone.utc).isoformat()
    with settings.feedback_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _persist_candidate(settings: Settings, candidate: CandidateMatch, feedback: UserFeedback) -> None:
    # Approved -> ready to promote; everything else -> learning data.
    # Keyed by the unique feedback id so feedback is appended, never overwritten.
    target_dir = settings.approved_dir if feedback.decision == FeedbackDecision.APPROVE else settings.feedback_dir
    payload = {"candidate": candidate.model_dump(mode="json"), "feedback": feedback.model_dump(mode="json")}
    out_path = target_dir / f"{feedback.id}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _store_in_neo4j(settings: Settings, candidate: CandidateMatch, feedback: UserFeedback) -> None:
    """Append the feedback as a :Feedback node; suggest a Pattern if applicable."""
    with Neo4jClient(settings) as client:
        client.store_feedback(feedback, candidate)
        if feedback.decision == FeedbackDecision.PARTLY_ACCURATE and feedback.suggested_pattern:
            client.upsert_pattern(Pattern(name=feedback.suggested_pattern), status="suggested")


def _demo() -> int:
    """Auto-approve the first pending candidate (handy for offline testing)."""
    settings = get_settings()
    pending = review_queue.list_pending(settings)
    if not pending:
        print("No pending candidates. Run generate_candidates first.")
        return 1
    candidate = pending[0]
    feedback = UserFeedback(
        candidate_id=candidate.id,
        decision=FeedbackDecision.APPROVE,
        notes="demo auto-approval",
        reviewer="demo",
    )
    apply_feedback(feedback, settings)
    print(f"Approved candidate {candidate.id} "
          f"({candidate.source_ref.name} --{candidate.relationship}--> {candidate.target_ref.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
