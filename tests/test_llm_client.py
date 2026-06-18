"""LLM client: JSON extraction robustness, mock output, title guessing."""

from __future__ import annotations

import json

import pytest

from src.llm_client import MockClient, _guess_title, extract_json, get_llm_client
from src.schemas import MovieProfile


def test_extract_json_plain_object():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_array():
    assert extract_json("[1, 2, 3]") == [1, 2, 3]


def test_extract_json_strips_code_fence():
    text = "Here you go:\n```json\n{\"a\": 1}\n```\nthanks"
    assert extract_json(text) == {"a": 1}


def test_extract_json_prefers_direct_parse_over_embedded_fence():
    # Valid JSON whose string content contains a ```json fence must parse as-is,
    # not get hijacked by the fence regex. (This was a real bug.)
    payload = {"synopsis": "see ```json {\"x\": 1} ``` example", "title": "X"}
    text = json.dumps(payload)
    assert extract_json(text) == payload


def test_extract_json_raises_on_garbage():
    with pytest.raises(ValueError):
        extract_json("not json at all")


@pytest.mark.parametrize("note,expected", [
    ("Title: Inception\nstuff", "Inception"),
    ("# Inception (2010)\nstuff", "Inception"),
    ("Movie: Arrival", "Arrival"),
])
def test_guess_title(note, expected):
    # _guess_title isolates text after the prompt's "Notes to analyze" marker.
    prompt = f"## Notes to analyze\n\n{note}"
    assert _guess_title(prompt) == expected


def test_mock_client_returns_valid_profile():
    raw = MockClient().complete("system", "## Notes to analyze\n\n# Dune (2021)\n")
    profile = MovieProfile.model_validate(extract_json(raw))
    assert profile.title == "Dune"
    assert profile.characters and profile.characters[0].arc_pattern == "Rise and Fall"


def test_factory_returns_mock_when_offline(settings):
    assert get_llm_client(settings).name == "mock"
