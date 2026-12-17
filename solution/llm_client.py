"""Optional unified LLM client supporting OpenAI, Gemini, Groq, Anthropic, and Ollama via httpx."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings, estimate_cost_usd


@dataclass
class LLMResponse:
    """Structured LLM call result with token and cost telemetry."""

    data: dict[str, Any]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str


def _extract_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", text, re.S)
        if brace:
            text = brace.group(1)
    return json.loads(text)


def _post_with_retry(
    url: str,
    json_payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 12.0,
    max_retries: int = 2,
) -> httpx.Response:
    """POST with brief backoff on transient 429/503 rate-limit or capacity errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = httpx.post(url, headers=headers, json=json_payload, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
        except httpx.RequestError as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(0.5)
                continue
            raise
    assert last_exc is not None
    raise last_exc


class LLMClient:
    """Lightweight HTTP client for optional LLM inference with cost/token tracking."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = settings.llm_provider != "none"

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        use_fast_model: bool = False,
        timeout: float = 12.0,
    ) -> LLMResponse | None:
        """Call configured LLM provider expecting a JSON object; returns None if disabled or on failure."""
        if not self.enabled:
            return None

        models_to_try = [self.settings.llm_fast_model] if use_fast_model else [self.settings.llm_model]
        if use_fast_model and self.settings.llm_model != self.settings.llm_fast_model:
            models_to_try.append(self.settings.llm_model)

        for model in models_to_try:
            res = self._call_single_model(system_prompt, user_prompt, model=model, timeout=timeout)
            if res is not None:
                return res
        return None

    def _call_single_model(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        timeout: float = 12.0,
    ) -> LLMResponse | None:
        provider = self.settings.llm_provider
        api_key = self.settings.llm_api_key

        try:
            if provider in ("openai", "groq"):
                base = self.settings.llm_base_url or (
                    "https://api.groq.com/openai/v1" if provider == "groq" else "https://api.openai.com/v1"
                )
                url = f"{base.rstrip('/')}/chat/completions"
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                resp = _post_with_retry(url, payload, headers=headers, timeout=timeout)
                body = resp.json()
                text = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                in_tok = int(usage.get("prompt_tokens", 0))
                out_tok = int(usage.get("completion_tokens", 0))
                return LLMResponse(
                    data=_extract_json(text),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=estimate_cost_usd(model, in_tok, out_tok, provider),
                    model=model,
                )

            if provider == "gemini":
                base = self.settings.llm_base_url or "https://generativelanguage.googleapis.com/v1beta"
                url = f"{base.rstrip('/')}/models/{model}:generateContent?key={api_key}"
                payload = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
                }
                resp = _post_with_retry(url, payload, timeout=timeout)
                body = resp.json()
                text = body["candidates"][0]["content"]["parts"][0]["text"]
                usage = body.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount", 0))
                out_tok = int(usage.get("candidatesTokenCount", 0))
                return LLMResponse(
                    data=_extract_json(text),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=estimate_cost_usd(model, in_tok, out_tok, provider),
                    model=model,
                )

            if provider == "anthropic":
                base = self.settings.llm_base_url or "https://api.anthropic.com/v1"
                url = f"{base.rstrip('/')}/messages"
                headers = {
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                payload = {
                    "model": model,
                    "max_tokens": 900,
                    "temperature": 0.0,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                resp = _post_with_retry(url, payload, headers=headers, timeout=timeout)
                body = resp.json()
                text = body["content"][0]["text"]
                usage = body.get("usage", {})
                in_tok = int(usage.get("input_tokens", 0))
                out_tok = int(usage.get("output_tokens", 0))
                return LLMResponse(
                    data=_extract_json(text),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=estimate_cost_usd(model, in_tok, out_tok, provider),
                    model=model,
                )

            if provider == "ollama":
                base = self.settings.llm_base_url or "http://localhost:11434"
                url = f"{base.rstrip('/')}/api/chat"
                payload = {
                    "model": model,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.0},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                resp = _post_with_retry(url, payload, timeout=timeout)
                body = resp.json()
                text = body["message"]["content"]
                in_tok = int(body.get("prompt_eval_count", 0))
                out_tok = int(body.get("eval_count", 0))
                return LLMResponse(
                    data=_extract_json(text),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=0.0,
                    model=model,
                )
        except Exception:
            return None

        return None
