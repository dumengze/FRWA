from __future__ import annotations

import json

from src.model_clients.ollama import OllamaClient, extract_json


class FakeResponse:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code
        self.text = json.dumps(data)

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(self.text, response=self)

    def close(self):
        return None


class ByteStreamResponse(FakeResponse):
    def __init__(self, lines, status_code=200):
        super().__init__({}, status_code=status_code)
        self._lines = lines

    def iter_lines(self, decode_unicode=False):
        del decode_unicode
        yield from self._lines


def test_extract_json_removes_qwen_thinking_and_fences():
    value = extract_json('<think>hidden</think>\n```json\n{"ok": true}\n```')
    assert value == {"ok": True}


def test_extract_json_repairs_missing_commas_between_fields():
    value = extract_json("""{
      "profile": "reconstruction_only",
      "confidence": 0.8,
      "selected_step_ids": []
      "parameter_overrides": {},
      "missing_information": []
    }""")
    assert value["profile"] == "reconstruction_only"
    assert value["selected_step_ids"] == []
    assert value["parameter_overrides"] == {}


def test_native_ollama_falls_back_when_json_mode_is_rejected(monkeypatch):
    calls = []

    def fake_request(method, url, **kwargs):
        calls.append(kwargs["json"])
        if len(calls) == 1:
            return FakeResponse({"error": "unsupported format"}, status_code=400)
        return FakeResponse({"message": {"content": '{"ok": true}'}})

    monkeypatch.setattr('requests.request', fake_request)
    client = OllamaClient(model='qwen3:8b')
    result = client.chat_json(
        "system",
        "user",
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
    )
    assert result == {"ok": True}
    assert calls[0]["format"] == "json"
    assert "format" not in calls[1]


def test_native_ollama_health_and_structured_chat(monkeypatch):
    calls = []

    def fake_request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if url.endswith('/api/version'):
            return FakeResponse({"version": "1.2.3"})
        if url.endswith('/api/tags'):
            return FakeResponse({"models": [{"name": "qwen3:8b"}]})
        if url.endswith('/api/show'):
            return FakeResponse({"capabilities": ["completion"], "details": {"family": "qwen3"}})
        if url.endswith('/api/chat'):
            return FakeResponse({"message": {"content": '{"ok": true}'}})
        raise AssertionError(url)

    monkeypatch.setattr('requests.request', fake_request)
    client = OllamaClient(model='qwen3:8b')
    health = client.health()
    assert health["server_ok"]
    assert health["model_installed"]
    assert health["version"] == "1.2.3"
    result = client.chat_json(
        "system",
        "user",
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
    )
    assert result == {"ok": True}
    payload = next(kwargs["json"] for _, url, kwargs in calls if url.endswith('/api/chat'))
    assert payload["model"] == "qwen3:8b"
    assert payload["stream"] is False
    assert "think" not in payload
    assert payload["format"] == "json"
    assert "output_format" not in payload
    assert "JSON Schema" in payload["messages"][0]["content"]


def test_ollama_stream_accepts_bytes_lines(monkeypatch):
    chunks = []

    def fake_request(method, url, **kwargs):
        del method, url
        assert kwargs.get("stream") is True
        payload = {
            "message": {"content": '{"ok": true}'},
            "done": True,
        }
        return ByteStreamResponse(
            [
                b"data: " + json.dumps(payload).encode("utf-8"),
                b"[DONE]",
            ]
        )

    monkeypatch.setattr("requests.request", fake_request)
    client = OllamaClient(model="qwen3:8b")
    result = client.chat_stream(
        "system",
        "user",
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
        on_delta=lambda event: chunks.append(event.get("content") or ""),
    )
    assert result == {"ok": True}
    assert any(piece for piece in chunks)


def test_stream_line_text_decodes_bytes():
    from src.model_clients.ollama import _stream_line_text

    assert _stream_line_text(b'data: {"ok": true}') == 'data: {"ok": true}'
    assert _stream_line_text('data: {"ok": true}') == 'data: {"ok": true}'
    assert _stream_line_text(None) == ""


def test_make_model_supports_vllm_provider():
    from src.bootstrap import make_model
    from src.model_clients import OpenAICompatibleClient

    client = make_model({
        "provider": "vllm",
        "endpoint": "http://127.0.0.1:8000/v1",
        "model": "qwen2-vl",
    })
    assert isinstance(client, OpenAICompatibleClient)
    assert client.endpoint.endswith("/v1")
    assert client.model == "qwen2-vl"

def test_model_match_does_not_require_python39_removesuffix() -> None:
    assert OllamaClient._model_matches("qwen3:8b", "qwen3:8b")
    assert OllamaClient._model_matches("qwen3:8b", "qwen3:8b:latest")
    assert OllamaClient._model_matches("qwen3:8b:latest", "qwen3:8b")
    assert not OllamaClient._model_matches("qwen3:8b", "llama3:8b")

