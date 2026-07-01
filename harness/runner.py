import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from .backends import ModelBackend, safe_generate
from .pipeline import EvalPipeline
from .registry import build_backends, build_layers
from .result import EvalReport


@dataclass
class ExperimentConfig:
    experiment_name: str
    backends: dict[str, ModelBackend]
    pipeline: EvalPipeline
    dataset_path: str
    reporters: list[dict]
    raw: dict


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    """Applies dotted-path `key.path=value` overrides in place, e.g. "judge.type=ollama"
    sets config["judge"]["type"] = "ollama", creating intermediate dicts as needed.
    """
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"invalid override '{item}', expected key.path=value")
        path, value = item.split("=", 1)
        keys = path.split(".")
        node = config
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = _coerce_override_value(value)
    return config


def _coerce_override_value(value: str):
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def build_experiment(config_path: str, overrides: list[str] | None = None) -> ExperimentConfig:
    raw = load_config(config_path)
    if overrides:
        raw = apply_overrides(raw, overrides)

    backends = build_backends(raw.get("backends", {}))
    layers = build_layers(raw.get("layers", []), backends)
    pipeline = EvalPipeline(
        layers=layers,
        stop_on_fail=raw.get("stop_on_fail", False),
        max_concurrency=raw.get("max_concurrency", 4),
    )

    return ExperimentConfig(
        experiment_name=raw.get("experiment_name", Path(config_path).stem),
        backends=backends,
        pipeline=pipeline,
        dataset_path=raw["dataset"],
        reporters=raw.get("reporters", []),
        raw=raw,
    )


def load_dataset(dataset_path: str, tags: list[str] | None = None) -> list[dict]:
    with open(dataset_path) as f:
        dataset = json.load(f)

    if tags:
        wanted = set(tags)
        dataset = [ex for ex in dataset if wanted & set(ex.get("tags", []))]

    return dataset


async def generate_outputs_async(backend: ModelBackend, dataset: list[dict], max_concurrency: int = 4) -> list[dict]:
    """Fills in `output` for each example by calling the task backend concurrently.

    Sync SDKs (anthropic, requests) block, so each call runs in a thread via
    asyncio.to_thread and a semaphore caps in-flight calls -- local backends
    should be given a low max_concurrency (1-2), cloud backends can go higher
    subject to rate limits.
    """
    semaphore = asyncio.Semaphore(max_concurrency)

    async def fill(example: dict) -> dict:
        async with semaphore:
            text, latency_ms, error = await asyncio.to_thread(safe_generate, backend, example["input"])
            example = dict(example)
            example["output"] = text or ""
            example["_generation_latency_ms"] = latency_ms
            example["_generation_error"] = error
            return example

    return list(await asyncio.gather(*(fill(ex) for ex in dataset)))


def generate_outputs(backend: ModelBackend, dataset: list[dict], max_concurrency: int = 4) -> list[dict]:
    return asyncio.run(generate_outputs_async(backend, dataset, max_concurrency=max_concurrency))


def run_experiment(
    config_path: str,
    tags: list[str] | None = None,
    overrides: list[str] | None = None,
    task_backend_key: str = "task",
    run_reporters: bool = True,
) -> EvalReport:
    """Loads a YAML config end to end: builds backends/layers, generates task
    outputs, scores the dataset, and (by default) invokes the configured
    reporters. Returns the resulting EvalReport.
    """
    experiment = build_experiment(config_path, overrides=overrides)
    dataset = load_dataset(experiment.dataset_path, tags=tags)

    task_backend = experiment.backends.get(task_backend_key)
    if task_backend is not None:
        dataset = generate_outputs(task_backend, dataset, max_concurrency=experiment.pipeline.max_concurrency)

    report = experiment.pipeline.run_dataset(dataset, experiment_name=experiment.experiment_name)

    if run_reporters and experiment.reporters:
        from reporters import build_reporters

        for reporter in build_reporters(experiment.reporters):
            reporter.report(report)

    return report
