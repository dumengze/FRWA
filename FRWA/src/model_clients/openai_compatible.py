"""OpenAI-compatible local model client for vLLM and similar servers."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import requests

from src.model_clients.ollama import StructuredModelError, _stream_line_text, extract_json, validate_json_schema


def _contract_text(schema: dict[str, Any] | None) -> str:
    if not schema:
        return "Return exactly one valid JSON object and no surrounding prose."
    encoded = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return (
        "Return exactly one valid JSON object and no surrounding prose. "
        "The response must satisfy this JSON Schema:\n" + encoded
    )


class OpenAICompatibleClient:
    """Synchronous JSON-contract client for a local OpenAI-compatible endpoint.

    It is intended for local vLLM deployments as well as other servers exposing
    `/v1/chat/completions`. The class intentionally mirrors the small interface
    used by the agent (`configured`, `health`, `chat_json`, `vision_json`) so the
    planner, grounder, and observer remain provider-agnostic.
    """

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8000/v1",
        model: str = "",
        timeout: int = 120,
        api_key: str = "EMPTY",
        num_ctx: int = 8192,
        max_tokens: int = 2048,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model.strip()
        self.timeout = int(timeout)
        self.api_key = api_key or "EMPTY"
        self.num_ctx = int(num_ctx)
        self.max_tokens = int(max_tokens)

    @property
    def configured(self) -> bool:
        return bool(self.endpoint and self.model)

    def _url(self, path: str) -> str:
        return f"{self.endpoint}/{path.lstrip('/')}"

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        headers = kwargs.pop("headers", {}) or {}
        headers.setdefault("Authorization", f"Bearer {self.api_key}")
        headers.setdefault("Content-Type", "application/json")
        try:
            response = requests.request(
                method,
                self._url(path),
                timeout=kwargs.pop("timeout", self.timeout),
                headers=headers,
                **kwargs,
            )
        except requests.ConnectionError as exc:
            raise StructuredModelError(
                f"Cannot connect to the local OpenAI-compatible model server at {self.endpoint}."
            ) from exc
        except requests.Timeout as exc:
            raise StructuredModelError(
                f"Model {self.model or '<not configured>'} did not respond within {self.timeout}s."
            ) from exc
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            try:
                payload = response.json()
                detail = payload.get("error", response.text) if isinstance(payload, dict) else response.text
            except Exception:
                detail = response.text
            raise StructuredModelError(
                f"OpenAI-compatible request failed with HTTP {response.status_code}: {detail}"
            ) from exc
        return response

    def health(self, *, include_model_details: bool = True) -> dict[str, Any]:
        started = time.perf_counter()
        result: dict[str, Any] = {
            "endpoint": self.endpoint,
            "model": self.model,
            "server_ok": False,
            "model_installed": False,
            "version": "openai-compatible",
            "capabilities": ["chat", "vision"],
            "latency_ms": 0,
            "error": "",
        }
        try:
            payload = self._request("GET", "/models", timeout=min(self.timeout, 15)).json()
            result["server_ok"] = True
            models = payload.get("data", []) if isinstance(payload, dict) else []
            names = [str(item.get("id", "")) for item in models if isinstance(item, dict)]
            result["installed_models"] = names
            result["model_installed"] = self.model in names or not names
        except StructuredModelError as exc:
            result["error"] = str(exc)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000)
        return result

    def chat_json(self, system: str, user: str, *, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.configured:
            raise StructuredModelError("The OpenAI-compatible text model is not configured.")
        payload = self._chat_payload(system + "\n\n" + _contract_text(schema), user)
        data = self._request("POST", "/chat/completions", json=payload).json()
        value = extract_json(self._message_content(data))
        if schema:
            validate_json_schema(value, schema)
        return value

    def chat_stream(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        on_delta: Any | None = None,
    ) -> dict[str, Any]:
        if not self.configured:
            raise StructuredModelError("The OpenAI-compatible text model is not configured.")
        payload = self._chat_payload(system + "\n\n" + _contract_text(schema), user)
        payload["stream"] = True
        response = self._request(
            "POST",
            "/chat/completions",
            json=payload,
            stream=True,
            timeout=(15, max(30, self.timeout)),
        )
        chunks: list[str] = []
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                line = _stream_line_text(raw_line)
                if not line:
                    continue
                if line == "data: [DONE]" or line == "[DONE]":
                    break
                if line.startswith("data:"):
                    line = line[5:].strip()
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices:
                    continue
                delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                piece = str(delta.get("content") or "") if isinstance(delta, dict) else ""
                if piece:
                    chunks.append(piece)
                    if callable(on_delta):
                        on_delta({"thinking": "", "content": piece})
        finally:
            response.close()
        content = "".join(chunks)
        value = extract_json(content)
        if schema:
            validate_json_schema(value, schema)
        return value

    def vision_json(
        self,
        image_path: str,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.configured:
            raise StructuredModelError("The OpenAI-compatible vision model is not configured.")
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(image_path)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        payload = self._chat_payload(system + "\n\n" + _contract_text(schema), user)
        payload["messages"][1]["content"] = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ]
        data = self._request("POST", "/chat/completions", json=payload).json()
        value = extract_json(self._message_content(data))
        if schema:
            validate_json_schema(value, schema)
        return value

    def _chat_payload(self, system: str, user: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }

    @staticmethod
    def _message_content(data: Any) -> str:
        if not isinstance(data, dict):
            raise StructuredModelError("The model server returned a non-object response.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise StructuredModelError("The model response has no choices.")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise StructuredModelError("The model response is missing a message object.")
        content = message.get("content")
        if isinstance(content, list):
            parts = [str(item.get("text", "")) for item in content if isinstance(item, dict)]
            content = "\n".join(part for part in parts if part)
        if not isinstance(content, str) or not content.strip():
            raise StructuredModelError("The model response is missing final content.")
        return content
