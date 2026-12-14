"""Thin wrapper around any OpenAI-compatible API (OpenAI, Groq, Gemini, Ollama...)."""
import json
import re

from .config import Settings


class ConfigError(RuntimeError):
    """Raised when the service is not configured (e.g. missing API key)."""


class LLMClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self._chat = None
        self._emb = None

    def _client(self, kind: str):
        from openai import OpenAI

        if kind == "chat":
            if self._chat is None:
                if not self.s.api_key:
                    raise ConfigError("LLM_API_KEY is not set on the server")
                self._chat = OpenAI(
                    api_key=self.s.api_key,
                    base_url=self.s.base_url,
                    timeout=self.s.llm_timeout,
                    max_retries=1,
                )
            return self._chat
        if self._emb is None:
            if not self.s.embedding_api_key:
                raise ConfigError("No API key available for embeddings")
            self._emb = OpenAI(
                api_key=self.s.embedding_api_key,
                base_url=self.s.embedding_base_url,
                timeout=15,
                max_retries=0,
            )
        return self._emb

    def chat_json(self, system: str, user: str) -> dict:
        """Ask the model for a JSON object and return it parsed."""
        import openai

        client = self._client("chat")
        kwargs = dict(
            model=self.s.llm_model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        try:
            resp = client.chat.completions.create(
                response_format={"type": "json_object"}, **kwargs
            )
        except openai.BadRequestError:
            # Some providers/models do not support JSON mode; the prompt still asks for JSON.
            resp = client.chat.completions.create(**kwargs)
        return parse_json_object(resp.choices[0].message.content or "")

    def embed(self, texts: list[str]) -> list[list[float]]:
        client = self._client("embed")
        resp = client.embeddings.create(model=self.s.embedding_model, input=texts)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


def parse_json_object(text: str) -> dict:
    text = text.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)  # tolerate ```json fences / chatter
        if not match:
            raise ValueError("Model did not return JSON")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Model JSON is not an object")
    return value
