import json
import random
import re
from pathlib import Path
from typing import Protocol

from .backends import ModelBackend, safe_generate
from .result import ScoreResult


class Scorer(Protocol):
    name: str

    def score(self, output: str, example: dict, config: dict) -> ScoreResult: ...


class RuleBasedScorer:
    """Layer 1 — free, no model call. Checks length and required/forbidden terms."""

    name = "rule_based"

    def score(self, output: str, example: dict, config: dict) -> ScoreResult:
        config = config or {}
        rules = config.get("rules", config)

        reasons = []
        output = output or ""

        max_length = rules.get("max_length")
        if max_length is not None and len(output) > max_length:
            reasons.append(f"output length {len(output)} exceeds max_length {max_length}")

        must_contain = rules.get("must_contain", [])
        missing = [term for term in must_contain if term.lower() not in output.lower()]
        if missing:
            reasons.append(f"missing required terms: {missing}")

        must_not_contain = rules.get("must_not_contain", [])
        found = [term for term in must_not_contain if term.lower() in output.lower()]
        if found:
            reasons.append(f"contains forbidden terms: {found}")

        passed = not reasons
        return ScoreResult(
            key=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            reason="; ".join(reasons) if reasons else "all rules passed",
        )


class SimilarityScorer:
    """Layer 2 — free, local embedding model. Cosine similarity vs. reference."""

    name = "similarity"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", model=None):
        self.model_name = model_name
        self._model = model

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def score(self, output: str, example: dict, config: dict) -> ScoreResult:
        config = config or {}
        reference = example.get("reference", "")
        threshold = config.get("threshold", 0.5)

        if not reference:
            return ScoreResult(
                key=self.name,
                score=0.0,
                passed=False,
                reason="no reference to compare against",
            )

        model = self._get_model()
        embeddings = model.encode([output or "", reference])
        similarity = self._cosine_similarity(embeddings[0], embeddings[1])
        similarity = max(0.0, min(1.0, similarity))

        return ScoreResult(
            key=self.name,
            score=similarity,
            passed=similarity >= threshold,
            reason=f"cosine similarity {similarity:.3f} (threshold {threshold})",
        )

    @staticmethod
    def _cosine_similarity(a, b) -> float:
        import numpy as np

        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-12
        return float(np.dot(a, b) / denom)


class LLMJudgeScorer:
    """Layer 3 — API cost or local GPU. Asks a backend to rate the output 1-5."""

    name = "llm_judge"

    def __init__(self, backend: ModelBackend):
        self.backend = backend

    def score(self, output: str, example: dict, config: dict) -> ScoreResult:
        config = config or {}
        rubric = config.get("rubric", "Rate this response for quality on a scale from 1 to 5.")
        threshold = config.get("threshold", 0.6)
        max_tokens = config.get("max_tokens", 300)

        prompt = self._build_prompt(output, example, rubric)
        text, latency_ms, error = safe_generate(self.backend, prompt, max_tokens=max_tokens)

        if error:
            return ScoreResult(
                key=self.name,
                score=0.0,
                passed=False,
                reason=f"judge call failed: {error}",
                latency_ms=latency_ms,
            )

        score, reason = self._parse_response(text)
        cost = getattr(self.backend, "last_cost_usd", None)
        return ScoreResult(
            key=self.name,
            score=score,
            passed=score >= threshold,
            reason=reason,
            latency_ms=latency_ms,
            cost_usd=cost,
        )

    def _build_prompt(self, output: str, example: dict, rubric: str) -> str:
        parts = [rubric, f"\nInput: {example.get('input', '')}", f"\nModel output: {output or ''}"]
        if example.get("reference"):
            parts.append(f"\nReference answer: {example['reference']}")
        if example.get("criteria"):
            parts.append(f"\nCriteria: {example['criteria']}")
        parts.append("\nRespond with exactly two lines:\nSCORE: <integer 1-5>\nREASON: <one sentence>")
        return "\n".join(parts)

    def _parse_response(self, text: str) -> tuple[float, str]:
        text = text or ""
        score_match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
        reason_match = re.search(r"REASON:\s*(.+)", text, re.IGNORECASE)
        reason = reason_match.group(1).strip() if reason_match else text.strip()

        if not score_match:
            return 0.0, f"could not parse judge score from response: {reason}"

        raw = float(score_match.group(1))
        normalized = max(0.0, min(1.0, (raw - 1) / 4))  # 1-5 -> 0.0-1.0
        return normalized, reason


class HumanReviewScorer:
    """Layer 4 — async queue, no blocking cost. Samples or escalates cases for human review."""

    name = "human_review"

    def __init__(self, queue_path: str = "results/human_review_queue.jsonl"):
        self.queue_path = Path(queue_path)

    def score(self, output: str, example: dict, config: dict) -> ScoreResult:
        config = config or {}
        sample_rate = config.get("sample_rate", 0.0)
        escalate_below = config.get("escalate_below")
        prior_score = config.get("_prior_score")

        should_sample = random.random() < sample_rate
        should_escalate = (
            escalate_below is not None and prior_score is not None and prior_score < escalate_below
        )

        if not (should_sample or should_escalate):
            return ScoreResult(
                key=self.name,
                score=1.0,
                passed=True,
                reason="not selected for human review",
            )

        reason = "escalated (below threshold)" if should_escalate else "sampled"
        self._enqueue(example, output, reason)
        return ScoreResult(
            key=self.name,
            score=0.5,
            passed=None,  # pending human judgement, does not block the pipeline
            reason=f"queued for human review ({reason})",
            metadata={"queued": True},
        )

    def _enqueue(self, example: dict, output: str, reason: str) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "id": example.get("id"),
            "input": example.get("input"),
            "output": output,
            "reason": reason,
        }
        with self.queue_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
