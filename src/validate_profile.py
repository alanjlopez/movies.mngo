"""Validate an extracted movie JSON file against the MovieProfile schema."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .schemas import MovieProfile


class ValidationReport:
    def __init__(self, path: Path, profile: MovieProfile | None, errors: list[str]):
        self.path = path
        self.profile = profile
        self.errors = errors

    @property
    def ok(self) -> bool:
        return not self.errors

    def __str__(self) -> str:
        if self.ok:
            p = self.profile
            return (
                f"OK  {self.path.name}: '{p.title}' "
                f"({len(p.characters)} characters, {len(p.themes)} themes, "
                f"{len(p.scenes)} scenes)"
            )
        lines = [f"FAIL {self.path.name}:"]
        lines.extend(f"  - {e}" for e in self.errors)
        return "\n".join(lines)


def validate_profile_file(path: str | Path) -> ValidationReport:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ValidationReport(path, None, [f"could not read JSON: {exc}"])

    try:
        profile = MovieProfile.model_validate(data)
    except ValidationError as exc:
        errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        return ValidationReport(path, None, errors)

    return ValidationReport(path, profile, [])


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: python -m src.validate_profile <profile.json> [...]")
        return 1
    failed = 0
    for path in argv:
        report = validate_profile_file(path)
        print(report)
        failed += 0 if report.ok else 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
