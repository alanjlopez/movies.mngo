"""Extract a structured MovieProfile from a markdown/text note.

Trust boundary
--------------
Extracted data is **not** trusted automatically and is **never** loaded into
Neo4J by this script. The flow is:

    data/raw/<note>.md
        -> LLM extraction (strict JSON)
        -> Pydantic validation
            success -> data/pending/extracted/<slug>.json   (awaits approval)
            failure -> data/pending/errors/<source>.json     (error + raw text)

Promotion from ``pending/extracted`` to the trusted ``data/extracted`` store is
a separate, human-gated step (see ``src.approve_extraction``).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from .config import Settings, get_settings
from .llm_client import extract_json, get_llm_client
from .schemas import MovieProfile, slugify

_SYSTEM = (
    "You extract structured movie knowledge as STRICT, valid JSON. "
    "Output a single JSON object and nothing else: no markdown, no code fences, "
    "no commentary. Extract: title, year, summary, themes, tropes, characters, "
    "character arcs, visual motifs, important scenes, and possible narrative patterns. "
    "Use only what the notes support; omit unknown fields."
)


@dataclass
class ExtractionResult:
    ok: bool
    source: str
    profile: Optional[MovieProfile] = None
    output_path: Optional[Path] = None
    error: Optional[str] = None
    error_path: Optional[Path] = None


def _load_prompt(settings: Settings) -> str:
    return (settings.prompts_dir / "movie_extraction_prompt.md").read_text(encoding="utf-8")


def extract_profile(note_text: str, settings: Settings | None = None) -> MovieProfile:
    """Low-level: call the LLM and validate. Raises on parse/validation failure."""
    settings = settings or get_settings()
    client = get_llm_client(settings)
    prompt = _load_prompt(settings).replace("{{NOTE}}", note_text)

    raw_text = client.complete(_SYSTEM, prompt)
    data = extract_json(raw_text)  # raises ValueError if not parseable
    if not isinstance(data, dict):
        raise ValueError("Extraction expected a single JSON object from the LLM.")
    data.setdefault("source_note", note_text)
    return MovieProfile.model_validate(data)  # raises ValidationError on bad shape


def stage_extraction(note_text: str, source: str, settings: Settings | None = None) -> ExtractionResult:
    """Extract, validate, and stage to pending. Never loads into Neo4J.

    On validation failure the raw response and error are saved for inspection
    and no pending profile is written.
    """
    settings = settings or get_settings()
    client = get_llm_client(settings)

    # Capture the raw response so we can persist it if validation later fails.
    prompt = _load_prompt(settings).replace("{{NOTE}}", note_text)
    raw_text = client.complete(_SYSTEM, prompt)

    try:
        data = extract_json(raw_text)
        if not isinstance(data, dict):
            raise ValueError("Extraction expected a single JSON object from the LLM.")
        data.setdefault("source_note", note_text)
        profile = MovieProfile.model_validate(data)
    except (ValueError, ValidationError) as exc:
        err_path = _save_error(settings, source, raw_text, exc)
        _log_ingestion(settings, source, client.name, ok=False, error=str(exc))
        print(f"FAIL  {source}: validation failed -> {err_path}")
        return ExtractionResult(ok=False, source=source, error=str(exc), error_path=err_path)

    out_path = save_pending(profile, settings)
    _log_ingestion(settings, source, client.name, ok=True, profile=profile)
    print(f"OK    {source}: staged '{profile.title}' -> {out_path}  (provider: {client.name})")
    return ExtractionResult(ok=True, source=source, profile=profile, output_path=out_path)


def stage_extraction_file(note_path: str | Path, settings: Settings | None = None) -> ExtractionResult:
    settings = settings or get_settings()
    note_path = Path(note_path)
    return stage_extraction(note_path.read_text(encoding="utf-8"), note_path.name, settings)


def save_pending(profile: MovieProfile, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    out_path = settings.pending_extracted_dir / f"{slugify(profile.title or profile.name)}.json"
    out_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def _save_error(settings: Settings, source: str, raw_text: str, exc: Exception) -> Path:
    payload = {
        "source": source,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "raw_response": raw_text,
    }
    out_path = settings.pending_errors_dir / f"{slugify(Path(source).stem)}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def _log_ingestion(settings: Settings, source: str, provider: str, *, ok: bool,
                   profile: MovieProfile | None = None, error: str | None = None) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "provider": provider,
        "ok": ok,
        "status": "staged" if ok else "validation_error",
    }
    if profile is not None:
        record["movie_id"] = profile.id
        record["title"] = profile.title
        record["counts"] = {
            "characters": len(profile.characters), "themes": len(profile.themes),
            "tropes": len(profile.tropes), "motifs": len(profile.motifs),
            "scenes": len(profile.scenes), "patterns": len(profile.patterns),
        }
    if error is not None:
        record["error"] = error
    with settings.ingestion_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    settings = get_settings()
    paths = argv or [str(p) for p in sorted(settings.raw_dir.glob("*.md"))]
    if not paths:
        print("usage: python -m src.extract_movie <note.md> [...]  "
              "(or place markdown files in data/raw/)")
        return 1
    failures = 0
    for path in paths:
        result = stage_extraction_file(path, settings)
        failures += 0 if result.ok else 1
    print(f"\nDone: {len(paths) - failures} staged, {failures} failed. "
          "Review with src.approve_extraction before loading to Neo4J.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
