import pytest

from harness.backends import OllamaBackend
from harness.registry import build_backend, build_backends, build_layers, build_scorer
from harness.scorers import LLMJudgeScorer, RuleBasedScorer


def test_build_backend_constructs_registered_type():
    backend = build_backend({"type": "ollama", "model": "llama3", "host": "http://localhost:11434"})
    assert isinstance(backend, OllamaBackend)
    assert backend.model == "llama3"


def test_build_backend_unknown_type_raises():
    with pytest.raises(ValueError, match="unknown backend type"):
        build_backend({"type": "nonexistent"})


def test_build_backends_builds_map_by_name():
    backends = build_backends({"task": {"type": "ollama", "model": "llama3"}})
    assert set(backends.keys()) == {"task"}
    assert isinstance(backends["task"], OllamaBackend)


def test_build_scorer_rule_based_returns_remaining_config():
    scorer, config = build_scorer({"type": "rule_based", "rules": {"max_length": 100}}, backends={})
    assert isinstance(scorer, RuleBasedScorer)
    assert config == {"rules": {"max_length": 100}}


def test_build_scorer_llm_judge_resolves_backend_and_pops_it_from_config():
    backends = {"judge": build_backend({"type": "ollama", "model": "llama3"})}
    scorer, config = build_scorer({"type": "llm_judge", "backend": "judge", "rubric": "rate it"}, backends)

    assert isinstance(scorer, LLMJudgeScorer)
    assert scorer.backend is backends["judge"]
    assert config == {"rubric": "rate it"}  # "type" and "backend" popped, rubric remains


def test_build_scorer_llm_judge_missing_backend_raises():
    with pytest.raises(ValueError, match="unknown backend"):
        build_scorer({"type": "llm_judge", "backend": "missing"}, backends={})


def test_build_scorer_unknown_type_raises():
    with pytest.raises(ValueError, match="unknown scorer type"):
        build_scorer({"type": "nonexistent"}, backends={})


def test_build_layers_preserves_order():
    backends = {"judge": build_backend({"type": "ollama"})}
    layers_spec = [
        {"type": "rule_based", "rules": {"max_length": 10}},
        {"type": "llm_judge", "backend": "judge", "rubric": "x"},
    ]
    layers = build_layers(layers_spec, backends)

    assert len(layers) == 2
    assert isinstance(layers[0][0], RuleBasedScorer)
    assert isinstance(layers[1][0], LLMJudgeScorer)
