"""Extraction trust boundary: valid -> pending, invalid -> errors, never loads."""

from __future__ import annotations

import src.extract_movie as em


def test_stage_extraction_success_writes_pending(settings):
    result = em.stage_extraction("# Solaris (1972)\nA meditative sci-fi.",
                                 source="solaris.md", settings=settings)
    assert result.ok
    assert result.profile.title == "Solaris"
    assert result.output_path.exists()
    assert result.output_path.parent == settings.pending_extracted_dir
    # Nothing should be promoted to the trusted store automatically.
    assert not list(settings.extracted_dir.glob("*.json"))


def test_stage_extraction_logs_ingestion(settings):
    em.stage_extraction("# Stalker\n", source="stalker.md", settings=settings)
    log = settings.ingestion_log_path.read_text(encoding="utf-8").strip()
    assert '"status": "staged"' in log


def test_stage_extraction_failure_writes_error_not_pending(settings, monkeypatch):
    class BadClient:
        name = "bad"
        def complete(self, system, user):
            return '{"title": "Broken", "year": "not-an-int"}'

    monkeypatch.setattr(em, "get_llm_client", lambda s=None: BadClient())
    result = em.stage_extraction("# Broken\n", source="broken.md", settings=settings)

    assert not result.ok
    assert result.error_path.exists()
    assert result.error_path.parent == settings.pending_errors_dir
    # No pending profile written on failure.
    assert not list(settings.pending_extracted_dir.glob("*.json"))
    # The raw response is preserved for inspection.
    assert "Broken" in result.error_path.read_text(encoding="utf-8")


def test_stage_extraction_failure_on_unparseable_json(settings, monkeypatch):
    class GarbageClient:
        name = "garbage"
        def complete(self, system, user):
            return "I cannot help with that."

    monkeypatch.setattr(em, "get_llm_client", lambda s=None: GarbageClient())
    result = em.stage_extraction("# X\n", source="x.md", settings=settings)
    assert not result.ok
    assert result.error_path.exists()
