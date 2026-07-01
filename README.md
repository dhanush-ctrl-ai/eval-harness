# eval-harness

[![Tests](https://github.com/dhanush-ctrl-ai/eval-harness/actions/workflows/tests.yml/badge.svg)](https://github.com/dhanush-ctrl-ai/eval-harness/actions/workflows/tests.yml)

A configurable, plug-and-play evaluation pipeline for text-based LLM output. Supports local and cloud model backends, layered scoring (cheap checks first, expensive LLM judges last), and swapping any component via YAML — no code changes required.

```
Config (YAML) → Pipeline → Scorers
Backends: Claude / Ollama / Rust engine / HuggingFace
Reporting: local JSON+table / LangSmith
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Only install what you need — heavy/optional dependencies are lazy-imported:

| You want to use... | Also install |
|---|---|
| `claude` backend or `llm_judge` scorer with it | `anthropic` |
| `similarity` scorer | `sentence-transformers`, `numpy` |
| `hf_local` backend | `transformers`, `torch` |
| `langsmith` reporter | `langsmith` |
| `ollama` / `rust_engine` backends | `requests` (already in base install) |

## Quick start

```bash
python run_eval.py --config config/rust_concepts.yaml
```

This loads `config/rust_concepts.yaml`, generates outputs from the `task` backend, scores them through each layer, prints a results table, and writes `results/{experiment_name}_{timestamp}.json`.

## Configuring an experiment

A config wires together backends, a dataset, and an ordered list of scoring layers:

```yaml
experiment_name: rust-concepts-v1

backends:
  task:
    type: rust_engine       # what you're evaluating
    host: http://localhost:8080
  judge:
    type: claude            # who judges it
    model: claude-sonnet-4-6

dataset: datasets/rust_concepts.json

layers:
  - type: rule_based        # free — no model call
    rules:
      max_length: 800
      must_contain: ["ownership"]
      must_not_contain: ["I cannot", "as an AI"]
  - type: similarity         # free — local embedding model
    threshold: 0.65
  - type: llm_judge          # costs money/GPU
    backend: judge
    rubric: "Rate this Rust explanation for accuracy and clarity. 1-5."
  - type: human_review       # async queue, non-blocking
    sample_rate: 0.1
    escalate_below: 0.4

stop_on_fail: true    # skip remaining (paid) layers once a case fails
max_concurrency: 4

reporters:
  - type: local
```

Dataset files are JSON lists of cases:

```json
[
  {
    "id": "rust-001",
    "input": "Explain ownership in Rust",
    "reference": "Each value in Rust has a single owner...",
    "criteria": "Must mention single owner, scope, memory safety",
    "tags": ["ownership", "beginner"]
  }
]
```

## CLI

```bash
# Run a full eval
python run_eval.py --config config/rust_concepts.yaml

# Filter by tag
python run_eval.py --config config/rust_concepts.yaml --tags beginner

# Swap a backend without editing YAML
python run_eval.py --config config/rust_concepts.yaml --override backends.judge.type=ollama

# Compare two experiment result files
python run_eval.py --compare results/exp-v1.json results/exp-v2.json
```

`--override key.path=value` walks dotted paths into the config (creating nested dicts as needed) and coerces `true`/`false`/ints/floats automatically — the fastest way to switch between a cheap local dev loop and a full cloud eval.

## Adding your own backend, scorer, or reporter

Everything is registry-driven, so extending the system never touches the pipeline or CLI:

1. **Backend** — implement `generate(self, prompt: str, max_tokens: int = 500) -> str` (see [harness/backends.py](harness/backends.py)), then add it to `BACKEND_REGISTRY` in [harness/registry.py](harness/registry.py).
2. **Scorer** — implement `score(self, output: str, example: dict, config: dict) -> ScoreResult` (see [harness/scorers.py](harness/scorers.py)), then add it to `SCORER_REGISTRY`.
3. **Reporter** — implement `report(self, eval_report: EvalReport)` (see [reporters/local_reporter.py](reporters/local_reporter.py)), then add it to `REPORTER_REGISTRY` in [reporters/\_\_init\_\_.py](reporters/__init__.py).

Reference the new `type` name from YAML and it's live — no other code changes needed.

## Tests

```bash
pip install -r requirements-test.txt   # lightweight subset -- no torch/transformers/anthropic needed
pytest tests/ -v
```

All 55+ tests run against mocks/fakes — no live network calls, API keys, or running services required. CI runs this on every push/PR across Python 3.10-3.13 (see [.github/workflows/tests.yml](.github/workflows/tests.yml)).

## Project layout

```
eval-harness/
├── config/            # YAML experiment configs
├── harness/            # core: result, backends, scorers, registry, pipeline, runner
├── datasets/           # JSON eval datasets
├── reporters/          # local + langsmith reporters
├── tests/              # pytest suite, all mocked
├── requirements.txt
└── run_eval.py         # CLI entry point
```
