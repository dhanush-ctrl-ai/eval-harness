import json

import pytest

from harness.scorers import (
    HumanReviewScorer,
    LLMJudgeScorer,
    RuleBasedScorer,
    SimilarityScorer,
)


class FakeEmbeddingModel:
    """Returns pre-baked vectors keyed by input text for deterministic cosine sims."""

    def __init__(self, vectors: dict):
        self.vectors = vectors

    def encode(self, texts):
        return [self.vectors[t] for t in texts]


class FakeBackend:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.last_cost_usd = 0.0021

    def generate(self, prompt, max_tokens=500):
        if self.error is not None:
            raise self.error
        return self.response


# ---------- RuleBasedScorer ----------


def test_rule_based_scorer_passes_when_all_rules_satisfied():
    scorer = RuleBasedScorer()
    config = {"rules": {"max_length": 100, "must_contain": ["ownership"], "must_not_contain": ["as an AI"]}}
    result = scorer.score("Rust ownership means each value has one owner.", {}, config)
    assert result.passed is True
    assert result.score == 1.0


def test_rule_based_scorer_fails_on_missing_required_term():
    scorer = RuleBasedScorer()
    config = {"rules": {"must_contain": ["ownership"]}}
    result = scorer.score("This talks about pointers only.", {}, config)
    assert result.passed is False
    assert result.score == 0.0
    assert "ownership" in result.reason


def test_rule_based_scorer_fails_on_forbidden_term():
    scorer = RuleBasedScorer()
    config = {"rules": {"must_not_contain": ["I cannot"]}}
    result = scorer.score("I cannot help with that.", {}, config)
    assert result.passed is False


def test_rule_based_scorer_fails_on_max_length():
    scorer = RuleBasedScorer()
    config = {"rules": {"max_length": 5}}
    result = scorer.score("way too long", {}, config)
    assert result.passed is False


def test_rule_based_scorer_handles_empty_output():
    scorer = RuleBasedScorer()
    config = {"rules": {"must_contain": ["ownership"]}}
    result = scorer.score("", {}, config)
    assert result.passed is False


def test_rule_based_scorer_accepts_flat_config_without_rules_key():
    scorer = RuleBasedScorer()
    result = scorer.score("hello world", {}, {"must_contain": ["hello"]})
    assert result.passed is True


# ---------- SimilarityScorer ----------


def test_similarity_scorer_identical_vectors_scores_one():
    model = FakeEmbeddingModel({"same text": [1.0, 0.0], "same text ref": [1.0, 0.0]})
    scorer = SimilarityScorer(model=model)
    example = {"reference": "same text ref"}
    result = scorer.score("same text", example, {"threshold": 0.9})
    assert result.score == pytest.approx(1.0)
    assert result.passed is True


def test_similarity_scorer_orthogonal_vectors_scores_zero():
    model = FakeEmbeddingModel({"a": [1.0, 0.0], "b": [0.0, 1.0]})
    scorer = SimilarityScorer(model=model)
    result = scorer.score("a", {"reference": "b"}, {"threshold": 0.5})
    assert result.score == pytest.approx(0.0)
    assert result.passed is False


def test_similarity_scorer_missing_reference_fails():
    scorer = SimilarityScorer(model=FakeEmbeddingModel({}))
    result = scorer.score("anything", {}, {})
    assert result.passed is False
    assert result.score == 0.0


# ---------- LLMJudgeScorer ----------


def test_llm_judge_scorer_parses_score_and_reason():
    backend = FakeBackend(response="SCORE: 4\nREASON: Accurate and clear.")
    scorer = LLMJudgeScorer(backend=backend)
    example = {"input": "Explain ownership", "reference": "ref", "criteria": "mentions scope"}
    result = scorer.score("some output", example, {"rubric": "Rate 1-5", "threshold": 0.6})
    assert result.score == pytest.approx(0.75)  # (4-1)/4
    assert result.passed is True
    assert result.reason == "Accurate and clear."
    assert result.cost_usd == 0.0021


def test_llm_judge_scorer_below_threshold_fails():
    backend = FakeBackend(response="SCORE: 2\nREASON: Missed key points.")
    scorer = LLMJudgeScorer(backend=backend)
    result = scorer.score("output", {"input": "x"}, {"threshold": 0.6})
    assert result.passed is False


def test_llm_judge_scorer_handles_unparseable_response():
    backend = FakeBackend(response="I don't know how to rate this.")
    scorer = LLMJudgeScorer(backend=backend)
    result = scorer.score("output", {"input": "x"}, {})
    assert result.score == 0.0
    assert result.passed is False
    assert "could not parse" in result.reason


def test_llm_judge_scorer_handles_backend_error():
    backend = FakeBackend(error=ConnectionError("boom"))
    scorer = LLMJudgeScorer(backend=backend)
    result = scorer.score("output", {"input": "x"}, {})
    assert result.passed is False
    assert result.score == 0.0
    assert "judge call failed" in result.reason
    assert result.latency_ms is not None


# ---------- HumanReviewScorer ----------


def test_human_review_scorer_not_selected_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr("harness.scorers.random.random", lambda: 0.99)
    scorer = HumanReviewScorer(queue_path=str(tmp_path / "queue.jsonl"))
    result = scorer.score("output", {"id": "case-1"}, {"sample_rate": 0.1})
    assert result.passed is True
    assert not (tmp_path / "queue.jsonl").exists()


def test_human_review_scorer_sampled_writes_queue_entry(monkeypatch, tmp_path):
    monkeypatch.setattr("harness.scorers.random.random", lambda: 0.0)
    queue_path = tmp_path / "queue.jsonl"
    scorer = HumanReviewScorer(queue_path=str(queue_path))
    result = scorer.score("output text", {"id": "case-1", "input": "prompt"}, {"sample_rate": 1.0})
    assert result.passed is None
    assert queue_path.exists()
    entry = json.loads(queue_path.read_text().splitlines()[0])
    assert entry["id"] == "case-1"
    assert entry["reason"] == "sampled"


def test_human_review_scorer_escalates_below_threshold(monkeypatch, tmp_path):
    monkeypatch.setattr("harness.scorers.random.random", lambda: 0.99)
    queue_path = tmp_path / "queue.jsonl"
    scorer = HumanReviewScorer(queue_path=str(queue_path))
    config = {"sample_rate": 0.0, "escalate_below": 0.4, "_prior_score": 0.2}
    result = scorer.score("output", {"id": "case-2"}, config)
    assert result.passed is None
    entry = json.loads(queue_path.read_text().splitlines()[0])
    assert entry["reason"] == "escalated (below threshold)"
