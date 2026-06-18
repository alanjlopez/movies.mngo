"""Record reviewer decisions on candidate matches.

Effects of applying a :class:`UserFeedback`:

* the candidate's status in the review queue is updated
  (approve -> APPROVED, reject -> REJECTED, correct -> CORRECTED);
* the feedback is appended to ``logs/feedback_log.jsonl``;
* approved candidates are written to ``data/approved/`` (ready to promote);
* rejected/corrected candidates are written to ``data/feedback/`` as
  learning data.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from . import review_queue
from .config import Settings, get_settings
from .schemas import (
    CandidateMatch,
    FeedbackDecision,
    MatchStatus,
    UserFeedback,
)

_DECISION_TO_STATUS = {
    FeedbackDecision.APPROVE: MatchStatus.APPROVED,
    FeedbackDecision.REJECT: MatchStatus.REJECTED,
    FeedbackDecision.CORRECT: MatchStatus.CORRECTED,
}


def apply_feedback(feedback: UserFeedback, settings: Settings | None = None) -> CandidateMatch:
    settings = settings or get_settings()
    candidate = review_queue.get(feedback.candidate_id, settings)
    if candidate is None:
        raise KeyError(f"No candidate with id '{feedback.candidate_id}' in the review queue.")

    status = _DECISION_TO_STATUS[feedback.decision]
    review_queue.set_status(candidate.id, status, settings)
    candidate.status = status

    # Apply an inline correction so the promoted edge reflects the reviewer.
    if feedback.decision == FeedbackDecision.CORRECT:
        if feedback.corrected_relationship:
            candidate.relationship = feedback.corrected_relationship
        if feedback.corrected_target:
            candidate.target_ref = feedback.corrected_target

    _log_feedback(settings, feedback)
    _persist_candidate(settings, candidate, feedback)
    return candidate


def _log_feedback(settings: Settings, feedback: UserFeedback) -> None:
    record = feedback.model_dump(mode="json")
    record["logged_at"] = datetime.now(timezone.utc).isoformat()
    with settings.feedback_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _persist_candidate(settings: Settings, candidate: CandidateMatch, feedback: UserFeedback) -> None:
    # Approved -> ready to promote; everything else -> learning data.
    target_dir = settings.approved_dir if feedback.decision == FeedbackDecision.APPROVE else settings.feedback_dir
    payload = {"candidate": candidate.model_dump(mode="json"), "feedback": feedback.model_dump(mode="json")}
    out_path = target_dir / f"{candidate.id}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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
