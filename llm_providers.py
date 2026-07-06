"""Strategy-pattern LLM providers for action-item extraction.

Provider selection is driven entirely by config.yaml (`llm_provider`) — switching
between Claude, OpenAI, or a fully local Ollama model requires no code changes.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod

import requests

TASK_EXTRACTION_PROMPT = """You are given the transcript of a meeting, with speakers labeled \
(e.g. SPEAKER_00, SPEAKER_01). Extract concrete action items from it.

Return ONLY a JSON array (no prose, no markdown fences). Each element must have this shape:
{{"owner": "<speaker label or name, or null if unclear>", "task": "<action item>", "due": "<deadline if mentioned, else null>"}}

If there are no action items, return an empty JSON array: []

Transcript:
{transcript}
"""


class LLMProvider(ABC):
    """Common interface every action-item extraction backend implements."""

    @abstractmethod
    def extract_tasks(self, transcript: str) -> str:
        """Return a JSON string (array of {owner, task, due} objects) extracted from transcript."""
        raise NotImplementedError


class ClaudeProvider(LLMProvider):
    def __init__(self, model: str = "claude-sonnet-5", max_tokens: int = 4096, api_key: str | None = None):
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self._model = model
        self._max_tokens = max_tokens

    def extract_tasks(self, transcript: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            thinking={"type": "adaptive"},
            messages=[
                {"role": "user", "content": TASK_EXTRACTION_PROMPT.format(transcript=transcript)}
            ],
        )
        text = next((block.text for block in response.content if block.type == "text"), "[]")
        return text.strip()


class OpenAIProvider(LLMProvider):
    def __init__(self, model: str = "gpt-4o", max_tokens: int = 4096, api_key: str | None = None):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key) if api_key else OpenAI()
        self._model = model
        self._max_tokens = max_tokens

    def extract_tasks(self, transcript: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "user", "content": TASK_EXTRACTION_PROMPT.format(transcript=transcript)}
            ],
        )
        return response.choices[0].message.content.strip()


class OllamaProvider(LLMProvider):
    """Fully local, offline, zero-API-cost provider backed by a running `ollama serve`."""

    def __init__(self, model: str = "llama3.1", base_url: str = "http://localhost:11434"):
        self._model = model
        self._base_url = base_url.rstrip("/")

    def extract_tasks(self, transcript: str) -> str:
        response = requests.post(
            f"{self._base_url}/api/generate",
            json={
                "model": self._model,
                "prompt": TASK_EXTRACTION_PROMPT.format(transcript=transcript),
                "stream": False,
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["response"].strip()


def get_provider(config: dict) -> LLMProvider:
    """Build the configured LLMProvider from a parsed config.yaml dict."""
    provider_name = config.get("llm_provider", "ollama")
    llm_config = config.get("llm", {})

    if provider_name == "claude":
        opts = llm_config.get("claude", {})
        return ClaudeProvider(model=opts.get("model", "claude-sonnet-5"), max_tokens=opts.get("max_tokens", 4096))
    if provider_name == "openai":
        opts = llm_config.get("openai", {})
        return OpenAIProvider(model=opts.get("model", "gpt-4o"), max_tokens=opts.get("max_tokens", 4096))
    if provider_name == "ollama":
        opts = llm_config.get("ollama", {})
        return OllamaProvider(model=opts.get("model", "llama3.1"), base_url=opts.get("base_url", "http://localhost:11434"))

    raise ValueError(f"Unknown llm_provider: {provider_name!r} (expected 'claude', 'openai', or 'ollama')")


def parse_tasks_json(raw: str) -> list[dict]:
    """Best-effort parse of a provider's raw output into a list of task dicts."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []
