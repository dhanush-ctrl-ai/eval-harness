from .langsmith_reporter import LangSmithReporter
from .local_reporter import LocalReporter

REPORTER_REGISTRY = {
    "local": LocalReporter,
    "langsmith": LangSmithReporter,
}


def build_reporter(spec: dict):
    spec = dict(spec)
    reporter_type = spec.pop("type")
    try:
        cls = REPORTER_REGISTRY[reporter_type]
    except KeyError:
        raise ValueError(f"unknown reporter type '{reporter_type}', available: {list(REPORTER_REGISTRY)}")
    return cls(**spec)


def build_reporters(specs: list) -> list:
    return [build_reporter(spec) for spec in specs]
