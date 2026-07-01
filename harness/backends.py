import logging
import time
from typing import Protocol

logger = logging.getLogger(__name__)


class ModelBackend(Protocol):
    def generate(self, prompt: str, max_tokens: int = 500) -> str: ...


def safe_generate(backend: ModelBackend, prompt: str, max_tokens: int = 500):
    """Runs backend.generate, catching errors and timing the call.

    Returns (text, latency_ms, error). `text` is None and `error` is the
    stringified exception if the call failed.
    """
    start = time.monotonic()
    try:
        text = backend.generate(prompt, max_tokens=max_tokens)
        latency_ms = (time.monotonic() - start) * 1000
        return text, latency_ms, None
    except Exception as exc:
        latency_ms = (time.monotonic() - start) * 1000
        logger.warning("backend %s failed after %.1fms: %s", type(backend).__name__, latency_ms, exc)
        return None, latency_ms, str(exc)


# Rough $ per 1M tokens (input, output). Used only to give an order-of-magnitude
# cost signal on ScoreResult.cost_usd, not for billing.
_CLAUDE_PRICING_PER_1M = {
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-opus-4-7": (15.0, 75.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
_DEFAULT_PRICING = (3.0, 15.0)


class ClaudeBackend:
    """Cloud backend wrapping anthropic.Anthropic."""

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None, **kwargs):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key)
        self.last_cost_usd: float | None = None

    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        self.last_cost_usd = self._estimate_cost(response.usage)
        return "".join(block.text for block in response.content if block.type == "text")

    def _estimate_cost(self, usage) -> float:
        in_price, out_price = _CLAUDE_PRICING_PER_1M.get(self.model, _DEFAULT_PRICING)
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        return (input_tokens * in_price + output_tokens * out_price) / 1_000_000


class OllamaBackend:
    """Local backend calling a running Ollama server's /api/generate."""

    def __init__(self, model: str = "llama3", host: str = "http://localhost:11434", timeout: float = 60.0, **kwargs):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        import requests

        response = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["response"]


class RustInferenceEngineBackend:
    """Local backend calling a custom Rust inference engine's HTTP endpoint."""

    def __init__(
        self,
        host: str = "http://localhost:8080",
        endpoint: str = "/generate",
        timeout: float = 60.0,
        **kwargs,
    ):
        self.host = host.rstrip("/")
        self.endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        self.timeout = timeout

    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        import requests

        response = requests.post(
            f"{self.host}{self.endpoint}",
            json={"prompt": prompt, "max_tokens": max_tokens},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("output") or data.get("text") or data.get("response", "")


class HFLocalBackend:
    """Local backend wrapping a HuggingFace transformers pipeline()."""

    def __init__(self, model: str = "gpt2", task: str = "text-generation", device: int = -1, **kwargs):
        from transformers import pipeline

        self.model = model
        self._pipeline = pipeline(task, model=model, device=device)

    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        outputs = self._pipeline(prompt, max_new_tokens=max_tokens, num_return_sequences=1)
        text = outputs[0]["generated_text"]
        if text.startswith(prompt):
            text = text[len(prompt):]
        return text.strip()
