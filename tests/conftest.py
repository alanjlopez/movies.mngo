"""Shared pytest fixtures.

Every test runs against an isolated temp working directory with the LLM forced
to the offline ``mock`` provider and Neo4J unconfigured (dry-run). We do this by
pointing ``config.ROOT_DIR`` at a temp path and constructing a fresh ``Settings``
(bypassing the cached ``get_settings``), then passing that ``settings`` object
explicitly into the functions under test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import src.config as config_mod

# The real project root, captured before any monkeypatching, so we can copy the
# prompt templates that extraction depends on.
REAL_ROOT = Path(config_mod.__file__).resolve().parent.parent


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("NEO4J_URI", "")

    # Copy prompt templates into the temp root so extract_movie can find them.
    prompts = tmp_path / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    for f in (REAL_ROOT / "prompts").glob("*.md"):
        (prompts / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")

    s = config_mod.Settings()
    s.ensure_dirs()
    return s
