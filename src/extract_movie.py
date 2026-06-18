"""Extract a structured MovieProfile from a free-form note using the LLM."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings, get_settings
from .llm_client import complete_json, get_llm_client
from .schemas import MovieProfile, slugify

_SYSTEM = "You extract structured movie knowledge as strict JSON. Output JSON only."


def _load_prompt(settings: Settings) -> str:
    return (settings.prompts_dir / "movie_extraction_prompt.md").read_text(encoding="utf-8")


def extract_movie(note_text: str, source_name: str = "", settings: Settings | None = None) -> MovieProfile:
    """Turn raw note text into a validated :class:`MovieProfile`."""
    settings = settings or get_settings()
    client = get_llm_client(settings)
    prompt = _load_prompt(settings).replace("{{NOTE}}", note_text)

    raw = complete_json(client, _SYSTEM, prompt)
    if not isinstance(raw, dict):
        raise ValueError("Extraction expected a JSON object from the LLM.")
    raw.setdefault("source_note", note_text)

    profile = MovieProfile.model_validate(raw)
    _log_ingestion(settings, profile, source_name, client.name)
    return profile


def extract_movie_file(note_path: str | Path, settings: Settings | None = None) -> MovieProfile:
    """Extract from a note file and persist the profile to ``data/extracted``."""
    settings = settings or get_settings()
    note_path = Path(note_path)
    note_text = note_path.read_text(encoding="utf-8")

    profile = extract_movie(note_text, source_name=note_path.name, settings=settings)
    out_path = save_profile(profile, settings)
    print(f"Extracted '{profile.title}' -> {out_path}  (provider: {get_llm_client(settings).name})")
    return profile


def save_profile(profile: MovieProfile, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    out_path = settings.extracted_dir / f"{slugify(profile.title or profile.name)}.json"
    out_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def _log_ingestion(settings: Settings, profile: MovieProfile, source: str, provider: str) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "movie_id": profile.id,
        "title": profile.title,
        "source": source,
        "provider": provider,
        "counts": {
            "characters": len(profile.characters),
            "themes": len(profile.themes),
            "tropes": len(profile.tropes),
            "motifs": len(profile.motifs),
            "scenes": len(profile.scenes),
            "patterns": len(profile.patterns),
        },
    }
    with settings.ingestion_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: python -m src.extract_movie <note_path> [<note_path> ...]")
        return 1
    for path in argv:
        extract_movie_file(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
