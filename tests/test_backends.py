import sys
import types
from unittest.mock import MagicMock

import pytest

from harness.backends import (
    OllamaBackend,
    RustInferenceEngineBackend,
    safe_generate,
)


class FakeResponse:
    def __init__(self, json_data, status=200):
        self._json = json_data
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json


# ---------- OllamaBackend ----------


def test_ollama_backend_generate_returns_response_text(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse({"response": "Rust ownership means..."})

    monkeypatch.setattr("requests.post", fake_post)
    backend = OllamaBackend(model="llama3", host="http://localhost:11434")
    result = backend.generate("Explain ownership", max_tokens=200)

    assert result == "Rust ownership means..."
    assert captured["url"] == "http://localhost:11434/api/generate"
    assert captured["json"]["model"] == "llama3"
    assert captured["json"]["options"]["num_predict"] == 200


def test_ollama_backend_raises_on_http_error(monkeypatch):
    monkeypatch.setattr("requests.post", lambda url, json, timeout: FakeResponse({}, status=500))
    backend = OllamaBackend()
    with pytest.raises(RuntimeError):
        backend.generate("prompt")


# ---------- RustInferenceEngineBackend ----------


def test_rust_engine_backend_generate_returns_output_field(monkeypatch):
    monkeypatch.setattr("requests.post", lambda url, json, timeout: FakeResponse({"output": "generated text"}))
    backend = RustInferenceEngineBackend(host="http://localhost:8080")
    result = backend.generate("prompt")
    assert result == "generated text"


def test_rust_engine_backend_falls_back_to_text_field(monkeypatch):
    monkeypatch.setattr("requests.post", lambda url, json, timeout: FakeResponse({"text": "alt field"}))
    backend = RustInferenceEngineBackend()
    assert backend.generate("prompt") == "alt field"


def test_rust_engine_backend_uses_custom_endpoint(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        return FakeResponse({"output": "ok"})

    monkeypatch.setattr("requests.post", fake_post)
    backend = RustInferenceEngineBackend(host="http://localhost:9000", endpoint="/v1/infer")
    backend.generate("prompt")
    assert captured["url"] == "http://localhost:9000/v1/infer"


# ---------- ClaudeBackend (mocked anthropic client) ----------


def _make_claude_backend_with_mock_client():
    fake_anthropic_module = types.ModuleType("anthropic")

    mock_client = MagicMock()
    fake_anthropic_module.Anthropic = MagicMock(return_value=mock_client)
    sys.modules["anthropic"] = fake_anthropic_module

    from harness.backends import ClaudeBackend

    backend = ClaudeBackend(model="claude-sonnet-4-6", api_key="test-key")
    return backend, mock_client


def test_claude_backend_generate_extracts_text_and_estimates_cost():
    backend, mock_client = _make_claude_backend_with_mock_client()

    text_block = MagicMock(type="text", text="Ownership means single ownership.")
    usage = MagicMock(input_tokens=1000, output_tokens=500)
    mock_client.messages.create.return_value = MagicMock(content=[text_block], usage=usage)

    result = backend.generate("Explain ownership", max_tokens=300)

    assert result == "Ownership means single ownership."
    assert backend.last_cost_usd == pytest.approx((1000 * 3.0 + 500 * 15.0) / 1_000_000)
    mock_client.messages.create.assert_called_once()
    _, kwargs = mock_client.messages.create.call_args
    assert kwargs["model"] == "claude-sonnet-4-6"
    assert kwargs["max_tokens"] == 300


def test_claude_backend_unknown_model_uses_default_pricing():
    backend, mock_client = _make_claude_backend_with_mock_client()
    backend.model = "some-future-model"

    text_block = MagicMock(type="text", text="hi")
    usage = MagicMock(input_tokens=100, output_tokens=100)
    mock_client.messages.create.return_value = MagicMock(content=[text_block], usage=usage)

    backend.generate("prompt")
    assert backend.last_cost_usd == pytest.approx((100 * 3.0 + 100 * 15.0) / 1_000_000)


# ---------- safe_generate ----------


class RaisingBackend:
    def generate(self, prompt, max_tokens=500):
        raise ConnectionError("network down")


class WorkingBackend:
    def generate(self, prompt, max_tokens=500):
        return "ok"


def test_safe_generate_returns_text_and_latency_on_success():
    text, latency_ms, error = safe_generate(WorkingBackend(), "prompt")
    assert text == "ok"
    assert error is None
    assert latency_ms >= 0


def test_safe_generate_catches_exceptions_and_returns_error_string():
    text, latency_ms, error = safe_generate(RaisingBackend(), "prompt")
    assert text is None
    assert error == "network down"
    assert latency_ms >= 0
