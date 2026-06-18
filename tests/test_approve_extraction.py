"""Approval gate: pending -> trusted store, with re-validation."""

from __future__ import annotations

import pytest

import src.approve_extraction as ae
from src.extract_movie import stage_extraction


def _stage_one(settings):
    return stage_extraction("# Primer (2004)\nLow-budget time travel.",
                            source="primer.md", settings=settings)


def test_approve_moves_pending_to_extracted(settings):
    _stage_one(settings)
    [pending] = ae.list_pending(settings)

    dest = ae.approve(str(pending), settings)

    assert dest.exists()
    assert dest.parent == settings.extracted_dir
    assert not pending.exists()  # removed from pending once approved
    assert ae.list_pending(settings) == []


def test_approve_by_slug(settings):
    _stage_one(settings)
    dest = ae.approve("primer", settings)
    assert dest.exists()


def test_approve_all(settings):
    stage_extraction("# A\n", source="a.md", settings=settings)
    stage_extraction("# B\n", source="b.md", settings=settings)
    count = ae.approve_all(settings)
    assert count == 2
    assert len(list(settings.extracted_dir.glob("*.json"))) == 2


def test_approve_missing_raises(settings):
    with pytest.raises(FileNotFoundError):
        ae.approve("does-not-exist", settings)


def test_approve_revalidates(settings):
    _stage_one(settings)
    [pending] = ae.list_pending(settings)
    pending.write_text('{"title": "Primer", "year": "bad"}', encoding="utf-8")
    with pytest.raises(Exception):
        ae.approve(str(pending), settings)
