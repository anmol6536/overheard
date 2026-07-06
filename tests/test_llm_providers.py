"""Unit tests for llm_providers.py — all external SDKs/HTTP calls are mocked."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import llm_providers
from llm_providers import (
    ClaudeProvider,
    OllamaProvider,
    OpenAIProvider,
    get_provider,
    parse_tasks_json,
)


# --- OllamaProvider ---------------------------------------------------------


def test_ollama_provider_posts_and_returns_response_text(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": '[{"owner": "SPEAKER_00", "task": "send notes", "due": null}]'}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(llm_providers.requests, "post", fake_post)

    provider = OllamaProvider(model="llama3.1", base_url="http://localhost:11434")
    result = provider.extract_tasks("SPEAKER_00: I'll send the notes.")

    assert captured["url"] == "http://localhost:11434/api/generate"
    assert captured["json"]["model"] == "llama3.1"
    assert captured["json"]["stream"] is False
    assert "SPEAKER_00" in captured["json"]["prompt"]
    assert result == '[{"owner": "SPEAKER_00", "task": "send notes", "due": null}]'


def test_ollama_provider_strips_base_url_trailing_slash(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"response": "[]"})

    monkeypatch.setattr(llm_providers.requests, "post", fake_post)
    provider = OllamaProvider(base_url="http://localhost:11434/")
    provider.extract_tasks("hello")
    assert captured["url"] == "http://localhost:11434/api/generate"


# --- ClaudeProvider ----------------------------------------------------------


class _FakeTextBlock:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _FakeAnthropicClient:
    def __init__(self, *args, **kwargs):
        self.init_args = (args, kwargs)
        self.messages = SimpleNamespace(create=self._create)
        self.last_call = None

    def _create(self, **kwargs):
        self.last_call = kwargs
        return SimpleNamespace(content=[_FakeTextBlock(' [{"owner": null, "task": "follow up", "due": null}] ')])


def test_claude_provider_calls_anthropic_sdk_and_strips_response(monkeypatch):
    fake_client_holder = {}

    def fake_anthropic_ctor(*args, **kwargs):
        client = _FakeAnthropicClient(*args, **kwargs)
        fake_client_holder["client"] = client
        return client

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", fake_anthropic_ctor)

    provider = ClaudeProvider(model="claude-sonnet-5", max_tokens=1234)
    result = provider.extract_tasks("Alice: I'll follow up next week.")

    client = fake_client_holder["client"]
    assert client.last_call["model"] == "claude-sonnet-5"
    assert client.last_call["max_tokens"] == 1234
    assert client.last_call["thinking"] == {"type": "adaptive"}
    assert "Alice" in client.last_call["messages"][0]["content"]
    assert result == '[{"owner": null, "task": "follow up", "due": null}]'


def test_claude_provider_passes_api_key_when_given(monkeypatch):
    seen = {}

    def fake_anthropic_ctor(*args, **kwargs):
        seen.update(kwargs)
        return _FakeAnthropicClient()

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", fake_anthropic_ctor)
    ClaudeProvider(api_key="sk-ant-test")
    assert seen.get("api_key") == "sk-ant-test"


# --- OpenAIProvider ----------------------------------------------------------


class _FakeOpenAIClient:
    def __init__(self, *args, **kwargs):
        self.init_args = (args, kwargs)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.last_call = None

    def _create(self, **kwargs):
        self.last_call = kwargs
        message = SimpleNamespace(content="  []  ")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_openai_provider_calls_sdk_and_strips_response(monkeypatch):
    holder = {}

    def fake_openai_ctor(*args, **kwargs):
        client = _FakeOpenAIClient(*args, **kwargs)
        holder["client"] = client
        return client

    import openai

    monkeypatch.setattr(openai, "OpenAI", fake_openai_ctor)

    provider = OpenAIProvider(model="gpt-4o", max_tokens=2048)
    result = provider.extract_tasks("Bob: nothing to do here.")

    client = holder["client"]
    assert client.last_call["model"] == "gpt-4o"
    assert client.last_call["max_tokens"] == 2048
    assert result == "[]"


# --- parse_tasks_json ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('[{"owner": "A", "task": "do X", "due": null}]', [{"owner": "A", "task": "do X", "due": None}]),
        ("[]", []),
        ("not json at all", []),
        ('{"owner": "A"}', []),  # valid JSON but not a list
        ('```json\n[{"owner": "A", "task": "X", "due": null}]\n```', [{"owner": "A", "task": "X", "due": None}]),
        ("```\n[]\n```", []),
    ],
)
def test_parse_tasks_json(raw, expected):
    assert parse_tasks_json(raw) == expected


# --- get_provider factory ------------------------------------------------------


def test_get_provider_returns_ollama_by_default():
    provider = get_provider({"llm_provider": "ollama", "llm": {"ollama": {"model": "llama3.1"}}})
    assert isinstance(provider, OllamaProvider)


def test_get_provider_returns_claude(monkeypatch):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: _FakeAnthropicClient())
    provider = get_provider({"llm_provider": "claude", "llm": {"claude": {"model": "claude-sonnet-5"}}})
    assert isinstance(provider, ClaudeProvider)


def test_get_provider_returns_openai(monkeypatch):
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda *a, **k: _FakeOpenAIClient())
    provider = get_provider({"llm_provider": "openai", "llm": {"openai": {"model": "gpt-4o"}}})
    assert isinstance(provider, OpenAIProvider)


def test_get_provider_raises_on_unknown_provider():
    with pytest.raises(ValueError, match="Unknown llm_provider"):
        get_provider({"llm_provider": "carrier-pigeon"})
