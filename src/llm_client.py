"""LLM provider abstraction.

Supports two real backends plus an offline mock:

* ``AnthropicClient``  — Anthropic / Claude via the official SDK.
* ``LMStudioClient``   — a local LM Studio server (OpenAI-compatible API).
* ``MockClient``       — returns canned, schema-valid JSON so the whole
  pipeline runs with no network and no keys.

Every client implements ``complete(system, user) -> str``. The module-level
``complete_json`` helper parses a JSON object/array out of a completion,
tolerating Markdown code fences.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from .config import LLMProvider, Settings, get_settings


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - interface
        ...


# ---------------------------------------------------------------------------
# Real backends
# ---------------------------------------------------------------------------

class AnthropicClient:
    name = "anthropic"

    def __init__(self, settings: Settings):
        from anthropic import Anthropic  # imported lazily so the dep is optional

        self._client = Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.anthropic_model

    def complete(self, system: str, user: str) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")


class LMStudioClient:
    name = "lmstudio"

    def __init__(self, settings: Settings):
        from openai import OpenAI  # OpenAI-compatible client pointed at LM Studio

        self._client = OpenAI(
            base_url=settings.lmstudio_base_url,
            api_key=settings.lmstudio_api_key,
        )
        self._model = settings.lmstudio_model

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Offline mock
# ---------------------------------------------------------------------------

class MockClient:
    """Deterministic, offline stand-in.

    It inspects the prompt to decide whether an extraction or a candidate
    match is being requested, and returns plausible JSON either way.
    """

    name = "mock"

    def complete(self, system: str, user: str) -> str:
        combined = f"{system}\n{user}".lower()
        if "candidate" in combined or "connection" in combined:
            return json.dumps([])  # heuristic fallback handles candidates instead
        title = _guess_title(user)
        return json.dumps(_mock_movie_profile(title))


def _guess_title(prompt: str) -> str:
    # The note is appended after the prompt's "Notes to analyze" marker; isolate
    # it so we don't accidentally read the prompt's own scaffolding.
    marker = "notes to analyze"
    idx = prompt.lower().rfind(marker)
    text = prompt[idx + len(marker):] if idx != -1 else prompt

    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith(("title:", "movie:", "film:")):
            return s.split(":", 1)[1].strip()
    for line in text.splitlines():  # markdown H1, e.g. "# Inception (2010)"
        s = line.strip()
        if s.startswith("#"):
            title = re.sub(r"\s*\(\d{4}\)\s*$", "", s.lstrip("#").strip())
            return title or "Untitled"
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:80]
    return "Untitled"


def _mock_movie_profile(title: str) -> dict[str, Any]:
    return {
        "title": title,
        "name": title,
        "year": None,
        "directors": [],
        "genres": ["drama"],
        "logline": f"(mock) Auto-generated profile for '{title}'.",
        "synopsis": f"(mock) Placeholder synopsis for '{title}'. Configure a real "
                    "LLM provider in .env for genuine extraction.",
        "characters": [
            {"name": "Protagonist", "role": "protagonist",
             "description": "(mock) Primary character placeholder.",
             "arc": "(mock) rises then falls.", "arc_pattern": "Rise and Fall"}
        ],
        "themes": [
            {"name": "identity", "description": "(mock) placeholder theme", "salience": 0.6},
            {"name": "memory", "description": "(mock) placeholder theme", "salience": 0.4},
        ],
        "tropes": [{"name": "The Hero's Journey", "description": "(mock) placeholder trope"}],
        "motifs": [{"name": "Mirrors", "description": "(mock) placeholder motif",
                    "recurring_elements": ["reflections"]}],
        "scenes": [{"name": "Opening", "summary": "(mock) placeholder scene"}],
        "patterns": [{"name": "Rise and Fall", "description": "(mock) placeholder pattern",
                      "pattern_type": "narrative"}],
    }


# ---------------------------------------------------------------------------
# Factory & JSON helper
# ---------------------------------------------------------------------------

def get_llm_client(settings: Settings | None = None) -> LLMClient:
    settings = settings or get_settings()
    provider = settings.effective_llm_provider()
    if provider == LLMProvider.ANTHROPIC:
        return AnthropicClient(settings)
    if provider == LLMProvider.LMSTUDIO:
        return LMStudioClient(settings)
    return MockClient()


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of an LLM completion."""
    text = text.strip()
    # Try a direct parse first: clean JSON may itself contain code-fence-looking
    # substrings, so only fall back to fence-stripping if this fails.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = _FENCE_RE.search(text)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass
    # Fall back to the outermost {...} or [...] span.
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON from LLM output:\n{text[:500]}")


def complete_json(client: LLMClient, system: str, user: str) -> Any:
    """Run a completion and parse its JSON payload."""
    return extract_json(client.complete(system, user))
