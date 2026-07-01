from harness.pipeline import EvalPipeline
from harness.result import ScoreResult


class FixedScorer:
    """Test scorer that returns a pre-baked result and records whether it ran."""

    def __init__(self, name, score, passed, calls):
        self.name = name
        self._score = score
        self._passed = passed
        self.calls = calls

    def score(self, output, example, config):
        self.calls.append(self.name)
        return ScoreResult(key=self.name, score=self._score, passed=self._passed)


def make_dataset():
    return [
        {"id": "case-1", "input": "explain ownership", "output": "ownership means one owner"},
        {"id": "case-2", "input": "explain borrowing", "output": "borrowing without ownership"},
        {"id": "case-3", "input": "explain lifetimes", "output": "lifetimes track validity"},
    ]


def test_run_case_aggregates_scores_across_layers():
    calls = []
    layers = [
        (FixedScorer("rule_based", 1.0, True, calls), {}),
        (FixedScorer("similarity", 0.8, True, calls), {}),
    ]
    pipeline = EvalPipeline(layers=layers)
    result = pipeline.run_case("some output", {"id": "case-1", "input": "x"})

    assert result["overall_score"] == 0.9
    assert result["passed"] is True
    assert set(result["scores"].keys()) == {"rule_based", "similarity"}
    assert calls == ["rule_based", "similarity"]


def test_stop_on_fail_short_circuits_remaining_layers():
    calls = []
    layers = [
        (FixedScorer("rule_based", 0.0, False, calls), {}),
        (FixedScorer("similarity", 0.9, True, calls), {}),
        (FixedScorer("llm_judge", 0.9, True, calls), {}),
    ]
    pipeline = EvalPipeline(layers=layers, stop_on_fail=True)
    result = pipeline.run_case("bad output", {"id": "case-1", "input": "x"})

    assert calls == ["rule_based"]  # similarity and llm_judge never ran
    assert result["passed"] is False
    assert set(result["scores"].keys()) == {"rule_based"}


def test_stop_on_fail_false_runs_all_layers_even_after_failure():
    calls = []
    layers = [
        (FixedScorer("rule_based", 0.0, False, calls), {}),
        (FixedScorer("similarity", 0.9, True, calls), {}),
    ]
    pipeline = EvalPipeline(layers=layers, stop_on_fail=False)
    pipeline.run_case("bad output", {"id": "case-1", "input": "x"})

    assert calls == ["rule_based", "similarity"]


def test_human_review_pending_does_not_count_as_failure():
    calls = []
    layers = [
        (FixedScorer("rule_based", 1.0, True, calls), {}),
        (FixedScorer("human_review", 0.5, None, calls), {}),
    ]
    pipeline = EvalPipeline(layers=layers)
    result = pipeline.run_case("output", {"id": "case-1", "input": "x"})

    assert result["passed"] is True  # None (pending) doesn't fail the case


def test_run_dataset_produces_eval_report_structure():
    calls = []
    layers = [(FixedScorer("rule_based", 1.0, True, calls), {})]
    pipeline = EvalPipeline(layers=layers, max_concurrency=2)

    report = pipeline.run_dataset(make_dataset(), experiment_name="test-exp")

    assert report.experiment_name == "test-exp"
    assert report.total_cases == 3
    assert report.pass_rate == 1.0
    assert report.overall_score == 1.0
    assert report.failed_cases == []
    assert len(report.results) == 3
    assert {r["id"] for r in report.results} == {"case-1", "case-2", "case-3"}


def test_run_dataset_reports_failed_cases_and_pass_rate():
    calls = []

    class AlternatingScorer:
        name = "rule_based"

        def __init__(self):
            self.n = 0

        def score(self, output, example, config):
            self.n += 1
            passed = example["id"] != "case-2"
            return ScoreResult(key=self.name, score=1.0 if passed else 0.0, passed=passed)

    layers = [(AlternatingScorer(), {})]
    pipeline = EvalPipeline(layers=layers)

    report = pipeline.run_dataset(make_dataset())

    assert report.total_cases == 3
    assert report.pass_rate == 2 / 3
    assert len(report.failed_cases) == 1
    assert report.failed_cases[0]["id"] == "case-2"


def test_run_dataset_respects_max_concurrency_semaphore():
    import threading

    max_seen = {"value": 0}
    current = {"value": 0}
    lock = threading.Lock()

    class TrackingScorer:
        name = "rule_based"

        def score(self, output, example, config):
            with lock:
                current["value"] += 1
                max_seen["value"] = max(max_seen["value"], current["value"])
            import time

            time.sleep(0.05)
            with lock:
                current["value"] -= 1
            return ScoreResult(key=self.name, score=1.0, passed=True)

    dataset = [{"id": f"case-{i}", "input": "x", "output": "y"} for i in range(10)]
    pipeline = EvalPipeline(layers=[(TrackingScorer(), {})], max_concurrency=3)

    pipeline.run_dataset(dataset)

    assert max_seen["value"] <= 3
