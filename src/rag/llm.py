"""Minimal OpenAI-compatible chat client with no extra SDK dependency."""
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_API_BASE = "https://api.deepseek.com"
THINKING_MODES = ("enabled", "disabled")


@dataclass(frozen=True)
class ChatResult:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None


class OpenAICompatibleClient:
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, timeout: float = 120.0,
                 thinking: str | None = None):
        self.model = model or os.environ.get("RAG_MODEL") or DEEPSEEK_MODEL
        self.base_url = (base_url or os.environ.get("RAG_API_BASE") or
                         DEEPSEEK_API_BASE).rstrip("/")
        self.api_key = (api_key or os.environ.get("DEEPSEEK_API_KEY") or
                        os.environ.get("RAG_API_KEY"))
        default_thinking = "disabled" if "api.deepseek.com" in self.base_url else None
        self.thinking = thinking or os.environ.get("RAG_THINKING") or default_thinking
        self.timeout = timeout
        if not self.model:
            raise ValueError("model is required; pass --model or set RAG_MODEL")
        if not self.api_key:
            raise ValueError("API key is required; set DEEPSEEK_API_KEY or RAG_API_KEY")
        if self.thinking is not None and self.thinking not in THINKING_MODES:
            raise ValueError(f"thinking must be one of: {', '.join(THINKING_MODES)}")
        self.cache_identity = f"{self.base_url}|{self.model}|thinking={self.thinking}"

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0,
             max_tokens: int = 512) -> ChatResult:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.thinking is not None:
            body["thinking"] = {"type": self.thinking}
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload, method="POST",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code}: {detail[:500]}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected LLM response: {str(data)[:500]}") from exc
        usage = data.get("usage") or {}
        return ChatResult(text, usage.get("prompt_tokens"), usage.get("completion_tokens"))
