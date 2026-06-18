"""JSONL-backed queue of CandidateMatch objects awaiting review.

Pure file I/O — no external services. The queue lives at
``data/review_queue.jsonl``; each line is one serialized CandidateMatch.
"""

from __future__ import annotations

from pathlib import Path

from .config import Settings, get_settings
from .schemas import CandidateMatch, MatchStatus


def _path(settings: Settings) -> Path:
    return settings.review_queue_path


def load_all(settings: Settings | None = None) -> list[CandidateMatch]:
    settings = settings or get_settings()
    path = _path(settings)
    if not path.exists():
        return []
    out: list[CandidateMatch] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(CandidateMatch.model_validate_json(line))
    return out


def _save_all(candidates: list[CandidateMatch], settings: Settings) -> None:
    path = _path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in candidates:
            fh.write(c.model_dump_json() + "\n")


def add_candidates(new: list[CandidateMatch], settings: Settings | None = None) -> int:
    """Append candidates, skipping ids already present. Returns count added."""
    settings = settings or get_settings()
    existing = load_all(settings)
    known = {c.id for c in existing}
    added = [c for c in new if c.id not in known]
    if added:
        _save_all(existing + added, settings)
    return len(added)


def list_pending(settings: Settings | None = None) -> list[CandidateMatch]:
    return [c for c in load_all(settings) if c.status == MatchStatus.PENDING]


def get(candidate_id: str, settings: Settings | None = None) -> CandidateMatch | None:
    for c in load_all(settings):
        if c.id == candidate_id:
            return c
    return None


def set_status(candidate_id: str, status: MatchStatus, settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    candidates = load_all(settings)
    found = False
    for c in candidates:
        if c.id == candidate_id:
            c.status = status
            found = True
    if found:
        _save_all(candidates, settings)
    return found


def main() -> int:
    pending = list_pending()
    print(f"{len(pending)} pending candidate(s):")
    for c in pending:
        print(f"  [{c.confidence:.2f}] {c.source_ref.name} --{c.relationship}--> "
              f"{c.target_ref.name}  ({c.id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
