import logging

from harness.result import EvalReport

logger = logging.getLogger(__name__)


class LangSmithReporter:
    """Pushes an EvalReport to LangSmith as a traced experiment run with per-case feedback.

    Creates a dataset from the eval cases if one with `dataset_name` doesn't
    already exist, so repeated runs accumulate comparable experiments in the
    LangSmith UI. Requires the `langsmith` package and LANGCHAIN_API_KEY (or an
    injected `client`) -- both are optional at import time since the langsmith
    SDK is only pulled in when `report()` actually runs.
    """

    def __init__(self, project_name: str | None = None, dataset_name: str | None = None, client=None):
        self.project_name = project_name
        self.dataset_name = dataset_name
        self._client = client

    def _get_client(self):
        if self._client is None:
            from langsmith import Client

            self._client = Client()
        return self._client

    def report(self, eval_report: EvalReport):
        client = self._get_client()
        dataset_name = self.dataset_name or f"{eval_report.experiment_name}-dataset"

        self._ensure_dataset(client, dataset_name, eval_report)
        run_id = self._create_experiment_run(client, eval_report)
        for case in eval_report.results:
            self._push_case_feedback(client, run_id, case)

        return run_id

    def _ensure_dataset(self, client, dataset_name: str, eval_report: EvalReport):
        try:
            dataset = client.read_dataset(dataset_name=dataset_name)
        except Exception:
            dataset = client.create_dataset(dataset_name=dataset_name)
            for case in eval_report.results:
                client.create_example(
                    inputs={"input": case.get("input")},
                    outputs={"output": case.get("output")},
                    dataset_id=dataset.id,
                )
        return dataset

    def _create_experiment_run(self, client, eval_report: EvalReport):
        run = client.create_run(
            name=eval_report.experiment_name,
            run_type="chain",
            project_name=self.project_name,
            inputs={"experiment_name": eval_report.experiment_name},
            outputs={
                "overall_score": eval_report.overall_score,
                "pass_rate": eval_report.pass_rate,
                "total_cases": eval_report.total_cases,
            },
        )
        return getattr(run, "id", run)

    def _push_case_feedback(self, client, run_id, case: dict) -> None:
        for key, score in case.get("scores", {}).items():
            client.create_feedback(
                run_id=run_id,
                key=key,
                score=score.get("score"),
                comment=score.get("reason"),
            )
