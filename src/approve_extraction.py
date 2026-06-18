"""Promote a staged extraction from pending into the trusted store.

Extractions land in ``data/pending/extracted`` and are *not* trusted. A human
reviews them and approves the good ones, which copies them into
``data/extracted`` — the store that ``load_to_neo4j`` reads from. Approval
re-validates the JSON against :class:`MovieProfile` so a hand-edited pending
file can't slip through malformed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .config import Settings, get_settings
from .schemas import MovieProfile


def list_pending(settings: Settings | None = None) -> list[Path]:
    settings = settings or get_settings()
    return sorted(settings.pending_extracted_dir.glob("*.json"))


def approve(slug_or_path: str, settings: Settings | None = None) -> Path:
    """Validate and copy one pending extraction into ``data/extracted``."""
    settings = settings or get_settings()
    src = Path(slug_or_path)
    if not src.exists():
        src = settings.pending_extracted_dir / f"{Path(slug_or_path).stem}.json"
    if not src.exists():
        raise FileNotFoundError(f"No pending extraction for '{slug_or_path}'.")

    # Re-validate before trusting it.
    profile = MovieProfile.model_validate_json(src.read_text(encoding="utf-8"))
    dest = settings.extracted_dir / src.name
    dest.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    src.unlink()  # remove from pending now that it's approved
    print(f"Approved '{profile.title}' -> {dest}")
    return dest


def approve_all(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    pending = list_pending(settings)
    for path in pending:
        approve(str(path), settings)
    return len(pending)


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    settings = get_settings()

    if not argv:
        pending = list_pending(settings)
        print(f"{len(pending)} pending extraction(s):")
        for p in pending:
            print(f"  - {p.stem}")
        print("\nApprove with: python -m src.approve_extraction <slug|all>")
        return 0

    if argv[0] == "all":
        count = approve_all(settings)
        print(f"Approved {count} extraction(s).")
        return 0

    for slug in argv:
        approve(slug, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
