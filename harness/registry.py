from .backends import (
    ClaudeBackend,
    HFLocalBackend,
    OllamaBackend,
    RustInferenceEngineBackend,
)
from .scorers import (
    HumanReviewScorer,
    LLMJudgeScorer,
    RuleBasedScorer,
    SimilarityScorer,
)

BACKEND_REGISTRY = {
    "claude": ClaudeBackend,
    "ollama": OllamaBackend,
    "rust_engine": RustInferenceEngineBackend,
    "hf_local": HFLocalBackend,
}

SCORER_REGISTRY = {
    "rule_based": RuleBasedScorer,
    "similarity": SimilarityScorer,
    "llm_judge": LLMJudgeScorer,
    "human_review": HumanReviewScorer,
}


def build_backend(spec: dict):
    """spec: a single entry from the YAML `backends` map, e.g. {"type": "claude", "model": "..."}."""
    spec = dict(spec)
    backend_type = spec.pop("type")
    try:
        cls = BACKEND_REGISTRY[backend_type]
    except KeyError:
        raise ValueError(f"unknown backend type '{backend_type}', available: {list(BACKEND_REGISTRY)}")
    return cls(**spec)


def build_backends(backends_spec: dict) -> dict:
    """backends_spec: the YAML `backends` map, e.g. {"task": {...}, "judge": {...}}."""
    return {name: build_backend(spec) for name, spec in backends_spec.items()}


def build_scorer(layer: dict, backends: dict):
    """layer: a single entry from the YAML `layers` list.

    Returns (scorer_instance, runtime_config) where runtime_config is whatever
    remains of `layer` after popping `type` (and `backend`, for llm_judge) --
    exactly what gets passed as `config` to Scorer.score() at run time.
    """
    layer = dict(layer)
    scorer_type = layer.pop("type")
    try:
        cls = SCORER_REGISTRY[scorer_type]
    except KeyError:
        raise ValueError(f"unknown scorer type '{scorer_type}', available: {list(SCORER_REGISTRY)}")

    if scorer_type == "llm_judge":
        backend_key = layer.pop("backend", "judge")
        try:
            backend = backends[backend_key]
        except KeyError:
            raise ValueError(f"llm_judge layer references unknown backend '{backend_key}'")
        instance = cls(backend=backend)
    else:
        instance = cls()

    return instance, layer


def build_layers(layers_spec: list, backends: dict) -> list:
    """layers_spec: the YAML `layers` list. Returns [(scorer, config), ...] in order."""
    return [build_scorer(layer, backends) for layer in layers_spec]
