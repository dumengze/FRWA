"""Native Ollama client with prompt-grounded JSON contracts.

Planning, grounding, and verification all consume typed JSON contracts. Native
Ollama supports JSON mode, so this client requests it when a schema is supplied
and falls back to prompt-only contracts if an older or proxy backend rejects the
option. Returned JSON is still extracted, repaired for common local-model syntax
slips, and validated locally before any caller can use it.
"""

from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path
from typing import Any

import requests


class StructuredModelError(RuntimeError):
    """Raised when a local model call or response contract fails."""


def _stream_line_text(line: Any) -> str:
    """Normalize one streamed HTTP line to text.

    ``requests.Response.iter_lines(decode_unicode=True)`` still yields ``bytes``
    on some Windows/urllib3 combinations. Calling ``startswith("data:")`` on
    those bytes raises TypeError and aborts planning.
    """
    if line is None:
        return ""
    if isinstance(line, bytes):
        return line.decode("utf-8", errors="replace").strip()
    return str(line).strip()


def _balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    while start >= 0:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        start = text.find("{", start + 1)
    return None


_MISSING_COMMA_BEFORE_KEY = re.compile(
    r'(true|false|null|[0-9]+(?:\.[0-9]+)?|"(?:[^"\\]|\\.)*"|[}\]])\s*\n(\s*"[A-Za-z_][A-Za-z0-9_\-]*"\s*:)'
)


def _repair_common_json(text: str) -> str:
    """Repair syntax slips that small local models commonly make in JSON mode.

    This is intentionally conservative: it only removes trailing commas before a
    closing bracket/brace and inserts a comma between a completed JSON value and
    the next object key on the following line. It does not invent fields or
    change values.
    """
    repaired = re.sub(r",\s*([}\]])", r"\1", text.strip())
    previous = None
    while previous != repaired:
        previous = repaired
        repaired = _MISSING_COMMA_BEFORE_KEY.sub(r"\1,\n\2", repaired)
    return repaired


def _loads_json_object(candidate: str) -> dict[str, Any]:
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as first_exc:
        repaired = _repair_common_json(candidate)
        if repaired != candidate:
            try:
                value = json.loads(repaired)
            except json.JSONDecodeError:
                raise StructuredModelError(f"The model returned invalid JSON: {first_exc}") from first_exc
        else:
            raise StructuredModelError(f"The model returned invalid JSON: {first_exc}") from first_exc
    if not isinstance(value, dict):
        raise StructuredModelError("The top-level JSON value must be an object.")
    return value


def extract_json(text: str) -> dict[str, Any]:
    """Extract one JSON object from a model response and repair common syntax slips."""
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.S | re.I).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    candidate = cleaned if cleaned.startswith("{") and cleaned.endswith("}") else _balanced_json_object(cleaned)
    if not candidate:
        raise StructuredModelError("The model response did not contain a JSON object.")
    return _loads_json_object(candidate)


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    """Validate the JSON-schema subset used by this application."""
    if "anyOf" in schema:
        errors: list[str] = []
        for option in schema.get("anyOf", []):
            try:
                validate_json_schema(value, option, path)
                return
            except StructuredModelError as exc:
                errors.append(str(exc))
        raise StructuredModelError(f"{path} does not match any allowed schema option.")

    expected = schema.get("type")
    if isinstance(expected, list):
        if not any(_type_matches(value, item) for item in expected):
            raise StructuredModelError(f"{path} has the wrong type; expected one of {expected}.")
    elif isinstance(expected, str) and not _type_matches(value, expected):
        raise StructuredModelError(f"{path} has the wrong type; expected {expected}.")

    if "enum" in schema and value not in schema["enum"]:
        raise StructuredModelError(f"{path} must be one of {schema['enum']}.")

    if isinstance(value, dict):
        required = schema.get("required", [])
        missing = [name for name in required if name not in value]
        if missing:
            raise StructuredModelError(f"{path} is missing required fields: {', '.join(missing)}.")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise StructuredModelError(f"{path} contains unsupported fields: {', '.join(unknown)}.")
        for name, child in value.items():
            child_schema = properties.get(name)
            if isinstance(child_schema, dict):
                validate_json_schema(child, child_schema, f"{path}.{name}")

    if isinstance(value, list):
        minimum = schema.get("minItems")
        maximum = schema.get("maxItems")
        if isinstance(minimum, int) and len(value) < minimum:
            raise StructuredModelError(f"{path} must contain at least {minimum} items.")
        if isinstance(maximum, int) and len(value) > maximum:
            raise StructuredModelError(f"{path} must contain at most {maximum} items.")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                validate_json_schema(item, item_schema, f"{path}[{index}]")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and value < minimum:
            raise StructuredModelError(f"{path} must be >= {minimum}.")
        if maximum is not None and value > maximum:
            raise StructuredModelError(f"{path} must be <= {maximum}.")


def _contract_text(schema: dict[str, Any] | None) -> str:
    if not schema:
        return "Return exactly one valid JSON object and no surrounding prose."
    encoded = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return (
        "Return exactly one valid JSON object and no surrounding prose. "
        "The response must satisfy this JSON Schema:\n" + encoded
    )


class OllamaClient:
    """Synchronous client for one configured local Ollama model."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434",
        model: str = "",
        timeout: int = 120,
        keep_alive: str | int = "10m",
        num_ctx: int = 8192,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model.strip()
        self.timeout = int(timeout)
        self.keep_alive = keep_alive
        self.num_ctx = int(num_ctx)

    @property
    def configured(self) -> bool:
        return bool(self.endpoint and self.model)

    def _url(self, path: str) -> str:
        return f"{self.endpoint}/{path.lstrip('/')}"

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        try:
            response = requests.request(
                method,
                self._url(path),
                timeout=kwargs.pop("timeout", self.timeout),
                **kwargs,
            )
        except requests.ConnectionError as exc:
            raise StructuredModelError(
                f"Cannot connect to the local Ollama service at {self.endpoint}."
            ) from exc
        except requests.Timeout as exc:
            raise StructuredModelError(
                f"Ollama model {self.model or '<not configured>'} did not respond within {self.timeout}s."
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
                f"Ollama request failed with HTTP {response.status_code}: {detail}"
            ) from exc
        return response

    @staticmethod
    def _strip_latest_tag(model_name: str) -> str:
        # Python 3.8 does not provide str.removesuffix().  Keep this helper
        # explicit so the agent runs in older conda environments.
        suffix = ":latest"
        if model_name.endswith(suffix):
            return model_name[: -len(suffix)]
        return model_name

    @classmethod
    def _model_matches(cls, configured: str, installed: str) -> bool:
        return cls._strip_latest_tag(configured) == cls._strip_latest_tag(installed)

    def health(self, *, include_model_details: bool = True) -> dict[str, Any]:
        started = time.perf_counter()
        result: dict[str, Any] = {
            "endpoint": self.endpoint,
            "model": self.model,
            "server_ok": False,
            "model_installed": False,
            "version": "",
            "capabilities": [],
            "latency_ms": 0,
            "error": "",
        }
        try:
            version = self._request("GET", "/api/version", timeout=min(self.timeout, 10)).json()
            tags = self._request("GET", "/api/tags", timeout=min(self.timeout, 15)).json()
            result["server_ok"] = True
            result["version"] = str(version.get("version", "")) if isinstance(version, dict) else ""
            models = tags.get("models", []) if isinstance(tags, dict) else []
            installed_names = [
                str(item.get("name") or item.get("model") or "")
                for item in models
                if isinstance(item, dict)
            ]
            result["installed_models"] = installed_names
            result["model_installed"] = any(
                self._model_matches(self.model, name) for name in installed_names
            )
            if include_model_details and result["model_installed"]:
                detail = self._request(
                    "POST", "/api/show", json={"model": self.model}, timeout=min(self.timeout, 20)
                ).json()
                if isinstance(detail, dict):
                    result["capabilities"] = [str(item) for item in detail.get("capabilities", [])]
                    result["details"] = detail.get("details", {})
        except StructuredModelError as exc:
            result["error"] = str(exc)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000)
        return result

    def chat_json(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.configured:
            raise StructuredModelError("The Ollama text model is not configured.")
        return self._chat_json(system, user, schema=schema)

    def chat_stream(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        on_delta: Any | None = None,
    ) -> dict[str, Any]:
        if not self.configured:
            raise StructuredModelError("The Ollama text model is not configured.")
        contracted_system = system + "\n\n" + _contract_text(schema)
        content = self._chat_stream_content(contracted_system, user, schema=schema, on_delta=on_delta)
        try:
            return self._parse_json_content(content, schema)
        except StructuredModelError as original_error:
            if not schema:
                raise
            try:
                repaired = self._repair_with_model(content, schema)
                return self._parse_json_content(repaired, schema)
            except StructuredModelError as repair_error:
                raise StructuredModelError(
                    f"{original_error}; JSON repair attempt also failed: {repair_error}"
                ) from repair_error

    def _chat_stream_content(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None,
        on_delta: Any | None = None,
        images: list[str] | None = None,
    ) -> str:
        payload = self._chat_payload(system, user, json_mode=bool(schema))
        payload["stream"] = True
        if images:
            payload["messages"][1]["images"] = images
        timeout = (15, max(30, self.timeout))
        try:
            response = self._request("POST", "/api/chat", json=payload, stream=True, timeout=timeout)
        except StructuredModelError as exc:
            if schema and "Ollama request failed with HTTP" in str(exc):
                payload = self._chat_payload(system, user, json_mode=False)
                payload["stream"] = True
                if images:
                    payload["messages"][1]["images"] = images
                response = self._request("POST", "/api/chat", json=payload, stream=True, timeout=timeout)
            else:
                raise
        chunks: list[str] = []
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                line = _stream_line_text(raw_line)
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                message = data.get("message") if isinstance(data.get("message"), dict) else {}
                thinking = str(message.get("thinking") or "")
                delta = str(message.get("content") or "")
                if thinking and callable(on_delta):
                    on_delta({"thinking": thinking, "content": ""})
                if delta:
                    chunks.append(delta)
                    if callable(on_delta):
                        on_delta({"thinking": "", "content": delta})
                if data.get("done"):
                    break
        finally:
            response.close()
        content = "".join(chunks)
        if not content.strip():
            raise StructuredModelError("Ollama stream finished without plan content.")
        return content

    def vision_json(
        self,
        image_path: str,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.configured:
            raise StructuredModelError("The Ollama vision model is not configured.")
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(image_path)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return self._chat_json(system, user, schema=schema, images=[encoded])

    def _chat_json(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        images: list[str] | None = None,
    ) -> dict[str, Any]:
        contracted_system = system + "\n\n" + _contract_text(schema)
        content = self._chat_content(contracted_system, user, schema=schema, images=images)
        try:
            return self._parse_json_content(content, schema)
        except StructuredModelError as original_error:
            if not schema:
                raise
            try:
                repaired = self._repair_with_model(content, schema)
                return self._parse_json_content(repaired, schema)
            except StructuredModelError as repair_error:
                raise StructuredModelError(
                    f"{original_error}; JSON repair attempt also failed: {repair_error}"
                ) from repair_error

    def _chat_content(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None,
        images: list[str] | None = None,
    ) -> str:
        payload = self._chat_payload(system, user, json_mode=bool(schema))
        if images:
            payload["messages"][1]["images"] = images
        try:
            data = self._request("POST", "/api/chat", json=payload).json()
        except StructuredModelError as exc:
            # Some Ollama-compatible proxies reject the native `format` field.
            # Keep compatibility by retrying once with prompt-only enforcement.
            if schema and "Ollama request failed with HTTP" in str(exc):
                payload = self._chat_payload(system, user, json_mode=False)
                if images:
                    payload["messages"][1]["images"] = images
                data = self._request("POST", "/api/chat", json=payload).json()
            else:
                raise
        return self._message_content(data)

    def _repair_with_model(self, malformed_content: str, schema: dict[str, Any]) -> str:
        system = (
            "You repair malformed JSON emitted by another model. Return exactly one valid JSON object. "
            "Preserve the intended values when they are clear. Do not add prose.\n\n"
            + _contract_text(schema)
        )
        user = (
            "Repair this response into a valid JSON object satisfying the schema. "
            "Only fix JSON syntax or obvious schema-shape problems; do not invent operational facts.\n"
            "MALFORMED RESPONSE:\n"
            + malformed_content[:12000]
        )
        return self._chat_content(system, user, schema=schema)

    @staticmethod
    def _parse_json_content(content: str, schema: dict[str, Any] | None) -> dict[str, Any]:
        value = extract_json(content)
        if schema:
            validate_json_schema(value, schema)
        return value

    def _chat_payload(self, system: str, user: str, *, json_mode: bool = False) -> dict[str, Any]:
        # Keep the request to the common Ollama chat surface. Avoid
        # model-specific thinking flags; use native JSON mode only when a schema
        # call needs a structured contract, with a prompt-only fallback above.
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
        }
        if json_mode:
            payload["format"] = "json"
        return payload

    @staticmethod
    def _message_content(data: Any) -> str:
        if not isinstance(data, dict):
            raise StructuredModelError("Ollama returned a non-object response.")
        message = data.get("message")
        if not isinstance(message, dict):
            raise StructuredModelError("Ollama response is missing the message object.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise StructuredModelError("Ollama response is missing final content.")
        return content
