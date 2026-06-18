"""Generate candidate connections between movies for human review.

Three strategies:

* **LLM** (when configured) — prompts the model with two movie summaries and
  asks for proposed connections.
* **Heuristic** (always available) — finds shared themes/tropes/motifs between
  every pair of movies and proposes a connection scored by overlap.
* **Vector** (optional) — embeds each movie and proposes ``SIMILAR_TO`` links
  for pairs whose embeddings are close, catching relatedness that doesn't share
  identical labels. Works offline via the local embedder.

All produce :class:`CandidateMatch` objects that land in the review queue.
"""

from __future__ import annotations

from itertools import combinations

from . import review_queue
from .config import Settings, get_settings
from .embeddings import cosine_similarity, get_embedder
from .llm_client import complete_json, get_llm_client
from .schemas import (
    CandidateMatch,
    CharacterProfile,
    MatchType,
    MovieProfile,
    NodeRef,
    character_id,
    slugify,
)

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


def _character_ref(profile: MovieProfile, character: CharacterProfile) -> NodeRef:
    title = profile.title or profile.name
    return NodeRef(label="Character", id=character_id(title, character.name), name=character.name)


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
            evidence=shared,
            confidence=round(confidence, 2),
        ))
    return out


def character_arc_candidates(profiles: list[MovieProfile]) -> list[CandidateMatch]:
    """Propose PARALLEL_ARC links between characters that share an arc pattern.

    This is what surfaces cross-movie character connections like Neo <-> Truman:
    both characters carry the same ``arc_pattern``, so they are candidates for a
    reviewer-approved ``(Character)-[:PARALLEL_ARC]->(Character)`` edge.
    """
    # Collect (profile, character) for every character that names an arc pattern.
    arced = [
        (profile, character)
        for profile in profiles
        for character in profile.characters
        if character.arc_pattern
    ]
    out: list[CandidateMatch] = []
    for (pa, ca), (pb, cb) in combinations(arced, 2):
        if pa.id == pb.id:
            continue  # same movie; we want cross-movie parallels
        if slugify(ca.arc_pattern) != slugify(cb.arc_pattern):
            continue
        out.append(CandidateMatch(
            match_type=MatchType.CHARACTER_CHARACTER,
            source_ref=_character_ref(pa, ca),
            target_ref=_character_ref(pb, cb),
            relationship="PARALLEL_ARC",
            rationale=f"Both {ca.name} and {cb.name} follow the pattern "
                      f"'{ca.arc_pattern}'.",
            evidence=[ca.arc_pattern],
            confidence=0.6,
        ))
    return out


def _summarize(p: MovieProfile) -> str:
    return (
        f"Title: {p.title}\nLogline: {p.logline}\n"
        f"Themes: {', '.join(t.name for t in p.themes)}\n"
        f"Tropes: {', '.join(t.name for t in p.tropes)}\n"
        f"Motifs: {', '.join(t.name for t in p.motifs)}"
    )


def _embedding_text(p: MovieProfile) -> str:
    """Representative text used to embed a movie for similarity search."""
    parts = [
        p.title or p.name, p.logline, p.synopsis,
        " ".join(t.name for t in p.themes),
        " ".join(t.name for t in p.tropes),
        " ".join(t.name for t in p.motifs),
        " ".join(t.name for t in p.patterns),
    ]
    return "\n".join(part for part in parts if part)


def vector_candidates(profiles: list[MovieProfile], settings: Settings) -> list[CandidateMatch]:
    """Propose SIMILAR_TO links for movie pairs with close embeddings."""
    if len(profiles) < 2:
        return []
    embedder = get_embedder(settings)
    vectors = embedder.embed([_embedding_text(p) for p in profiles])
    threshold = settings.vector_similarity_threshold

    out: list[CandidateMatch] = []
    for (a, va), (b, vb) in combinations(zip(profiles, vectors), 2):
        score = cosine_similarity(va, vb)
        if score < threshold:
            continue
        out.append(CandidateMatch(
            match_type=MatchType.MOVIE_MOVIE,
            source_ref=_movie_ref(a),
            target_ref=_movie_ref(b),
            relationship="SIMILAR_TO",
            rationale=f"Embedding similarity {score:.2f} (>= {threshold}) via {embedder.name}.",
            evidence=[f"cosine={score:.2f}"],
            confidence=round(min(score, 1.0), 2),
        ))
    return out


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


def generate_candidates(settings: Settings | None = None, use_llm: bool | None = None,
                        include_vector: bool = False) -> list[CandidateMatch]:
    """Generate candidates across all extracted movie pairs and enqueue them.

    The LLM/heuristic strategy proposes shared-element links; set
    ``include_vector`` to also add embedding-based ``SIMILAR_TO`` candidates.
    """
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

    # Character-level parallels (shared arc patterns across movies) are always
    # generated — they're core to the v1.0 connection queries.
    character = character_arc_candidates(profiles)
    candidates.extend(character)

    strategy = "LLM" if use_llm else "heuristic"
    strategy += f"+character ({len(character)})"
    if include_vector:
        vector = vector_candidates(profiles, settings)
        candidates.extend(vector)
        strategy += f"+vector ({len(vector)})"

    added = review_queue.add_candidates(candidates, settings)
    print(f"Generated {len(candidates)} candidate(s) via {strategy}; {added} new added to the queue.")
    return candidates


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = argv if argv is not None else sys.argv[1:]
    generate_candidates(include_vector="--vector" in argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
