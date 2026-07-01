from dataclasses import dataclass, field


@dataclass
class ScoreResult:
    key: str
    score: float  # always 0.0 - 1.0
    passed: bool | None = None
    reason: str = ""
    metadata: dict = field(default_factory=dict)
    latency_ms: float | None = None
    cost_usd: float | None = None


@dataclass
class EvalReport:
    experiment_name: str
    results: list[dict]
    overall_score: float
    pass_rate: float
    total_cases: int
    failed_cases: list[dict]
