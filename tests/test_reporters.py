import json

import pytest

from harness.result import EvalReport
from reporters.langsmith_reporter import LangSmithReporter
from reporters.local_reporter import LocalReporter


def make_report():
    return EvalReport(
        experiment_name="test-exp",
        results=[
            {
                "id": "case-1",
                "input": "Explain ownership in Rust in great detail please",
                "output": "Rust ownership...",
                "overall_score": 0.9,
                "passed": True,
                "scores": {
                    "rule_based": {"key": "rule_based", "score": 1.0, "passed": True, "reason": "ok"},
                    "llm_judge": {"key": "llm_judge", "score": 0.8, "passed": True, "reason": "good"},
                },
            },
            {
                "id": "case-2",
                "input": "What is Box<T>?",
                "output": "not sure",
                "overall_score": 0.2,
                "passed": False,
                "scores": {
                    "rule_based": {"key": "rule_based", "score": 0.0, "passed": False, "reason": "missing terms"},
                },
            },
        ],
        overall_score=0.55,
        pass_rate=0.5,
        total_cases=2,
        failed_cases=[{"id": "case-2"}],
    )


# ---------- LocalReporter ----------


def test_local_reporter_writes_json_file(tmp_path):
    reporter = LocalReporter(results_dir=str(tmp_path), print_table=False)
    report = make_report()

    path = reporter.report(report)

    assert path.exists()
    assert path.name.startswith("test-exp_")
    data = json.loads(path.read_text())
    assert data["experiment_name"] == "test-exp"
    assert data["total_cases"] == 2
    assert len(data["results"]) == 2


def test_local_reporter_prints_table(tmp_path, capsys):
    reporter = LocalReporter(results_dir=str(tmp_path), print_table=True)
    reporter.report(make_report())

    out = capsys.readouterr().out
    assert "test-exp" in out
    assert "overall score" in out
    assert "pass rate" in out


# ---------- LangSmithReporter ----------


class FakeDataset:
    def __init__(self, id):
        self.id = id


class FakeRun:
    def __init__(self, id):
        self.id = id


class FakeLangSmithClient:
    def __init__(self, dataset_exists=False):
        self.dataset_exists = dataset_exists
        self.created_datasets = []
        self.created_examples = []
        self.created_runs = []
        self.feedback = []

    def read_dataset(self, dataset_name):
        if not self.dataset_exists:
            raise ValueError("not found")
        return FakeDataset(id="existing-dataset")

    def create_dataset(self, dataset_name):
        self.created_datasets.append(dataset_name)
        return FakeDataset(id="new-dataset")

    def create_example(self, inputs, outputs, dataset_id):
        self.created_examples.append((inputs, outputs, dataset_id))

    def create_run(self, name, run_type, project_name, inputs, outputs):
        self.created_runs.append((name, run_type, inputs, outputs))
        return FakeRun(id="run-123")

    def create_feedback(self, run_id, key, score, comment):
        self.feedback.append((run_id, key, score, comment))


def test_langsmith_reporter_creates_dataset_when_missing():
    client = FakeLangSmithClient(dataset_exists=False)
    reporter = LangSmithReporter(client=client)

    reporter.report(make_report())

    assert client.created_datasets == ["test-exp-dataset"]
    assert len(client.created_examples) == 2


def test_langsmith_reporter_skips_dataset_creation_when_exists():
    client = FakeLangSmithClient(dataset_exists=True)
    reporter = LangSmithReporter(client=client)

    reporter.report(make_report())

    assert client.created_datasets == []
    assert client.created_examples == []


def test_langsmith_reporter_pushes_feedback_for_each_score():
    client = FakeLangSmithClient(dataset_exists=True)
    reporter = LangSmithReporter(client=client)

    run_id = reporter.report(make_report())

    assert run_id == "run-123"
    # case-1 has 2 score keys, case-2 has 1 -> 3 feedback entries total
    assert len(client.feedback) == 3
    keys = {f[1] for f in client.feedback}
    assert keys == {"rule_based", "llm_judge"}
