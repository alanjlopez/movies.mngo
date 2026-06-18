"""Generate candidate connections between movies for human review.

Two strategies:

* **LLM** (when configured) — prompts the model with two movie summaries and
  asks for proposed connections.
* **Heuristic** (always available) — finds shared themes/tropes/motifs between
  every pair of movies and proposes a connection scored by overlap.

Both produce :class:`CandidateMatch` objects that land in the review queue.
"""

from __future__ import annotations

from itertools import combinations

from . import review_queue
from .config import Settings, get_settings
from .llm_client import complete_json, get_llm_client
from .schemas import CandidateMatch, MatchType, MovieProfile, NodeRef

_SYSTEM = "You propose movie connections as strict JSON. Output JSON only."

# Shared-element specs: (profile attr, MatchType, relationship)
_SHARED_SPECS = [
    ("themes", MatchType.THEME_SHARED, "SHARES_THEME"),
    ("tropes", MatchType.TROPE_SHARED, "SHARES_TROPE"),
    ("motifs", MatchType.MOTIF_SHARED, "SHARES_MOTIF"),
    ("patterns", MatchType.PATTERN_SHARED, "SHARES_PATTERN"),
]


def _load_profiles(settings: Settings) -> list[MovieProfile]:
    profiles: list[MovieProfile] = []
    for path in sorted(settings.extracted_dir.glob("*.json")):
        try:
            profiles.append(MovieProfile.model_validate_json(path.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            continue
    return profiles


def _movie_ref(p: MovieProfile) -> NodeRef:
    return NodeRef(label="Movie", id=p.id, name=p.title or p.name)


def heuristic_candidates(a: MovieProfile, b: MovieProfile) -> list[CandidateMatch]:
    """Propose connections from shared named elements between two movies."""
    out: list[CandidateMatch] = []
    for attr, match_type, rel in _SHARED_SPECS:
        a_items = {item.id: item.name for item in getattr(a, attr)}
        b_ids = {item.id for item in getattr(b, attr)}
        shared = sorted(name for _id, name in a_items.items() if _id in b_ids)
        if not shared:
            continue
        # Confidence grows with overlap, capped below the "certain" range.
        confidence = min(0.4 + 0.15 * len(shared), 0.85)
        out.append(CandidateMatch(
            match_type=match_type,
            source_ref=_movie_ref(a),
            target_ref=_movie_ref(b),
            relationship=rel,
            rationale=f"Both share {attr}: {', '.join(shared)}.",
            confidence=round(confidence, 2),
        ))
    return out


def _summarize(p: MovieProfile) -> str:
    return (
        f"Title: {p.title}\nLogline: {p.logline}\n"
        f"Themes: {', '.join(t.name for t in p.themes)}\n"
        f"Tropes: {', '.join(t.name for t in p.tropes)}\n"
        f"Motifs: {', '.join(t.name for t in p.motifs)}"
    )


def llm_candidates(a: MovieProfile, b: MovieProfile, settings: Settings) -> list[CandidateMatch]:
    client = get_llm_client(settings)
    template = (settings.prompts_dir / "candidate_match_prompt.md").read_text(encoding="utf-8")
    prompt = template.replace("{{MOVIE_A}}", _summarize(a)).replace("{{MOVIE_B}}", _summarize(b))
    raw = complete_json(client, _SYSTEM, prompt)
    items = raw if isinstance(raw, list) else raw.get("matches", [])
    out: list[CandidateMatch] = []
    for item in items:
        try:
            out.append(CandidateMatch.model_validate(item))
        except Exception:  # noqa: BLE001 - skip malformed suggestions
            continue
    return out


def generate_candidates(settings: Settings | None = None, use_llm: bool | None = None) -> list[CandidateMatch]:
    """Generate candidates across all extracted movie pairs and enqueue them."""
    settings = settings or get_settings()
    use_llm = settings.has_llm() if use_llm is None else use_llm
    profiles = _load_profiles(settings)
    if len(profiles) < 2:
        print("Need at least 2 extracted movies to generate candidates.")
        return []

    candidates: list[CandidateMatch] = []
    for a, b in combinations(profiles, 2):
        pair = llm_candidates(a, b, settings) if use_llm else []
        if not pair:  # fall back to / always include the heuristic
            pair = heuristic_candidates(a, b)
        candidates.extend(pair)

    added = review_queue.add_candidates(candidates, settings)
    strategy = "LLM" if use_llm else "heuristic"
    print(f"Generated {len(candidates)} candidate(s) via {strategy}; {added} new added to the queue.")
    return candidates


if __name__ == "__main__":
    generate_candidates()
