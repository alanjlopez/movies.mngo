"""Pydantic schemas for the AI Movie Wiki.

These models are the contract between the LLM, the local JSON storage, and
Neo4J. They are deliberately permissive about extra keys (``extra="ignore"``)
so that slightly-off LLM output still validates instead of crashing the
pipeline.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def slugify(value: str) -> str:
    """Turn an arbitrary name into a stable, id-friendly slug."""
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-") or "unknown"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class _Base(BaseModel):
    """Common config for every model in the system."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class IdentifiedModel(_Base):
    """A named entity with a deterministic slug id derived from its name."""

    name: str
    id: Optional[str] = None

    def model_post_init(self, __context) -> None:  # noqa: D401
        if not self.id:
            self.id = slugify(self.name)


# ---------------------------------------------------------------------------
# Enums (controlled vocabularies)
# ---------------------------------------------------------------------------

class CharacterRole(str, Enum):
    PROTAGONIST = "protagonist"
    ANTAGONIST = "antagonist"
    DEUTERAGONIST = "deuteragonist"
    SUPPORTING = "supporting"
    MINOR = "minor"
    ENSEMBLE = "ensemble"
    UNKNOWN = "unknown"


class PatternType(str, Enum):
    NARRATIVE = "narrative"
    STRUCTURAL = "structural"
    CHARACTER_ARC = "character_arc"
    VISUAL = "visual"
    THEMATIC = "thematic"
    OTHER = "other"


class MatchType(str, Enum):
    MOVIE_MOVIE = "movie_movie"
    CHARACTER_CHARACTER = "character_character"
    SCENE_SCENE = "scene_scene"
    THEME_SHARED = "theme_shared"
    TROPE_SHARED = "trope_shared"
    MOTIF_SHARED = "motif_shared"
    PATTERN_SHARED = "pattern_shared"


class MatchStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CORRECTED = "corrected"


class FeedbackDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    CORRECT = "correct"


# ---------------------------------------------------------------------------
# Knowledge primitives
# ---------------------------------------------------------------------------

class Theme(IdentifiedModel):
    """An abstract idea a movie explores (e.g. 'memory', 'identity')."""

    description: str = ""
    salience: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="How central the theme is to the work (0-1).",
    )


class Trope(IdentifiedModel):
    """A recognizable storytelling convention or device."""

    description: str = ""
    tvtropes_name: Optional[str] = None


class VisualMotif(IdentifiedModel):
    """A recurring visual element used to reinforce meaning."""

    description: str = ""
    recurring_elements: list[str] = Field(default_factory=list)


class Scene(IdentifiedModel):
    """A notable scene within a movie.

    ``name`` (from IdentifiedModel) doubles as the scene title.
    """

    summary: str = ""
    characters: list[str] = Field(default_factory=list, description="Character names present.")
    themes: list[str] = Field(default_factory=list)
    motifs: list[str] = Field(default_factory=list)
    timestamp: Optional[str] = Field(default=None, description="Approx. time, e.g. '01:12:30'.")
    act: Optional[int] = Field(default=None, ge=1, le=5)


class Pattern(IdentifiedModel):
    """A reusable narrative/structural pattern that can span works."""

    description: str = ""
    pattern_type: PatternType = PatternType.NARRATIVE
    applies_to: list[str] = Field(default_factory=list, description="Movie/character names this applies to.")


class CharacterProfile(IdentifiedModel):
    """A character within a single movie."""

    aliases: list[str] = Field(default_factory=list)
    role: CharacterRole = CharacterRole.UNKNOWN
    description: str = ""
    traits: list[str] = Field(default_factory=list)
    arc: str = Field(default="", description="Free-text description of the character's arc.")
    arc_pattern: Optional[str] = Field(
        default=None,
        description="Name of a narrative Pattern this arc embodies; links Character -[:HAS_ARC]-> Pattern.",
    )
    themes: list[str] = Field(default_factory=list)
    tropes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level movie container
# ---------------------------------------------------------------------------

class MovieProfile(IdentifiedModel):
    """Structured knowledge extracted for one movie.

    ``name`` (from IdentifiedModel) mirrors the movie title. ``title`` is the
    field the LLM populates, so ``name`` is made optional here and synced from
    ``title`` during post-init.
    """

    name: str = ""  # overrides the required field on IdentifiedModel
    title: Optional[str] = None
    year: Optional[int] = Field(default=None, ge=1888, le=2100)
    directors: list[str] = Field(default_factory=list)
    genres: list[str] = Field(default_factory=list)
    logline: str = ""
    synopsis: str = ""

    characters: list[CharacterProfile] = Field(default_factory=list)
    themes: list[Theme] = Field(default_factory=list)
    tropes: list[Trope] = Field(default_factory=list)
    motifs: list[VisualMotif] = Field(default_factory=list)
    scenes: list[Scene] = Field(default_factory=list)
    patterns: list[Pattern] = Field(default_factory=list)

    source_note: str = ""
    extracted_at: datetime = Field(default_factory=_utcnow)

    def model_post_init(self, __context) -> None:
        # Keep `title` and `name` in sync; either may be supplied by the LLM.
        if not self.name and self.title:
            self.name = self.title
        if not self.title:
            self.title = self.name
        super().model_post_init(__context)


# ---------------------------------------------------------------------------
# Prediction & feedback
# ---------------------------------------------------------------------------

class NodeRef(_Base):
    """A typed reference to a node in the graph (or extracted data)."""

    label: str = Field(description="Node label, e.g. 'Movie', 'Character', 'Theme'.")
    id: str
    name: str = ""


class CandidateMatch(_Base):
    """A predicted connection between two entities, awaiting human review."""

    id: str = Field(default="")
    match_type: MatchType
    source_ref: NodeRef
    target_ref: NodeRef
    relationship: str = Field(description="Proposed Neo4J relationship type, e.g. 'SIMILAR_TO'.")
    rationale: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    status: MatchStatus = MatchStatus.PENDING
    created_at: datetime = Field(default_factory=_utcnow)

    def model_post_init(self, __context) -> None:
        if not self.id:
            self.id = slugify(
                f"{self.match_type.value}-{self.source_ref.id}-{self.relationship}-{self.target_ref.id}"
            )


class UserFeedback(_Base):
    """A reviewer's decision on a single candidate match.

    Rejected and corrected feedback is retained as learning data.
    """

    candidate_id: str
    decision: FeedbackDecision
    corrected_relationship: Optional[str] = None
    corrected_target: Optional[NodeRef] = None
    notes: str = ""
    reviewer: str = "anonymous"
    created_at: datetime = Field(default_factory=_utcnow)
