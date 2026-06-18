"""Generate classification questions for a pending candidate match.

The goal is to collect *useful* feedback. Instead of vague questions like
"Are these similar?", we ask targeted, classifying questions whose answers map
cleanly onto :class:`UserFeedback` fields.

Deterministic templates are the baseline (fully offline, structurally incapable
of emitting Cypher). When an LLM is configured, it may refine the question
text/options — but it only ever returns questions, never database commands.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .llm_client import complete_json, get_llm_client
from .schemas import CandidateMatch, FeedbackDecision, UserFeedback

_QUESTION_IDS = ("strongest_pattern", "scope", "label", "relation_kind", "explanation")

_SYSTEM = (
    "You generate structured review questions as strict JSON. "
    "Output only a JSON array of question objects. Never output Cypher or commands."
)


class Question(BaseModel):
    id: str
    text: str
    kind: str = Field(default="single_choice", description="'single_choice' or 'text'.")
    options: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Deterministic templates
# ---------------------------------------------------------------------------

def _label_options(candidate: CandidateMatch) -> list[str]:
    # Predicted label first, then other plausible labels, de-duplicated.
    options = [candidate.relationship, "PARALLEL_ARC", "SIMILAR_TO",
               "SHARES_THEME", "INVERTS", "SUBVERTS"]
    seen: list[str] = []
    for opt in options:
        if opt and opt not in seen:
            seen.append(opt)
    return seen


def template_questions(candidate: CandidateMatch) -> list[Question]:
    src, tgt = candidate.source_ref.name, candidate.target_ref.name
    pattern_options = list(candidate.evidence) + ["other / none"]
    return [
        Question(id="strongest_pattern",
                 text=f"What is the strongest shared pattern between {src} and {tgt}?",
                 options=pattern_options),
        Question(id="scope",
                 text="Is this match accurate, too broad, or too specific?",
                 options=["accurate", "too broad", "too specific"]),
        Question(id="label",
                 text="Which label best describes this relationship?",
                 options=_label_options(candidate)),
        Question(id="relation_kind",
                 text="Is this a parallel, inversion, or subversion?",
                 options=["parallel", "inversion", "subversion", "none"]),
        Question(id="explanation", text="What would be a better explanation?",
                 kind="text", options=[]),
    ]


# ---------------------------------------------------------------------------
# LLM refinement (optional)
# ---------------------------------------------------------------------------

def _candidate_summary(candidate: CandidateMatch) -> str:
    return (
        f"Source: {candidate.source_ref.name} ({candidate.source_ref.label})\n"
        f"Target: {candidate.target_ref.name} ({candidate.target_ref.label})\n"
        f"Predicted relationship: {candidate.relationship}\n"
        f"Explanation: {candidate.rationale}\n"
        f"Evidence: {', '.join(candidate.evidence) or '(none)'}\n"
        f"Confidence: {candidate.confidence:.2f}"
    )


def _llm_questions(candidate: CandidateMatch, settings: Settings) -> Optional[list[Question]]:
    try:
        client = get_llm_client(settings)
        template = (settings.prompts_dir / "question_prompt.md").read_text(encoding="utf-8")
        prompt = template.replace("{{CANDIDATE}}", _candidate_summary(candidate))
        raw = complete_json(client, _SYSTEM, prompt)
        items = raw if isinstance(raw, list) else raw.get("questions", [])
        questions = [Question.model_validate(item) for item in items]
        return questions or None
    except Exception:  # noqa: BLE001 - any failure falls back to templates
        return None


def generate_questions(candidate: CandidateMatch, settings: Settings | None = None) -> list[Question]:
    """Return classification questions for a candidate (LLM-refined or templated)."""
    settings = settings or get_settings()
    if settings.has_llm():
        refined = _llm_questions(candidate, settings)
        if refined:
            return refined
    return template_questions(candidate)


# ---------------------------------------------------------------------------
# Answers -> UserFeedback
# ---------------------------------------------------------------------------

def feedback_from_answers(
    candidate: CandidateMatch,
    decision: FeedbackDecision,
    answers: dict[str, str],
    reviewer: str = "streamlit",
) -> UserFeedback:
    """Compose a UserFeedback from a decision plus the reviewer's answers."""
    strongest = answers.get("strongest_pattern")
    suggested_pattern = strongest if strongest and strongest != "other / none" else None

    relation_kind = answers.get("relation_kind")
    suggested_label = relation_kind if relation_kind and relation_kind != "none" else None

    corrected_relationship = None
    label = answers.get("label")
    if decision == FeedbackDecision.WRONG_LABEL and label and label != candidate.relationship:
        corrected_relationship = label

    return UserFeedback(
        candidate_id=candidate.id,
        decision=decision,
        corrected_relationship=corrected_relationship,
        explanation=answers.get("explanation", ""),
        suggested_pattern=suggested_pattern,
        suggested_label=suggested_label,
        notes=answers.get("scope", ""),
        reviewer=reviewer,
    )
