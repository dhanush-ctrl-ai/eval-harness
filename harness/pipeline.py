import asyncio
from dataclasses import asdict

from .result import EvalReport, ScoreResult
from .scorers import Scorer


class EvalPipeline:
    """Runs an ordered list of (scorer, config) layers over a dataset.

    Layers run cheapest-first by convention (rule_based -> similarity ->
    llm_judge -> human_review). When `stop_on_fail` is set, a layer that
    returns `passed=False` short-circuits the remaining layers for that case
    -- e.g. skipping a paid LLM judge call when free rule-based checks already
    failed.
    """

    def __init__(self, layers: list[tuple[Scorer, dict]], stop_on_fail: bool = False, max_concurrency: int = 4):
        self.layers = layers
        self.stop_on_fail = stop_on_fail
        self.max_concurrency = max_concurrency

    def run_case(self, output: str, example: dict) -> dict:
        layer_results: list[ScoreResult] = []
        prior_score = None

        for scorer, config in self.layers:
            layer_config = dict(config)
            layer_config["_prior_score"] = prior_score

            result = scorer.score(output, example, layer_config)
            layer_results.append(result)
            prior_score = result.score

            if self.stop_on_fail and result.passed is False:
                break

        return self._build_case_result(output, example, layer_results)

    def _build_case_result(self, output: str, example: dict, layer_results: list[ScoreResult]) -> dict:
        overall_score = self._aggregate(layer_results)
        # None (pending human review) does not count as a failure.
        case_passed = all(r.passed is not False for r in layer_results)
        return {
            "id": example.get("id"),
            "input": example.get("input"),
            "output": output,
            "overall_score": overall_score,
            "passed": case_passed,
            "scores": {r.key: asdict(r) for r in layer_results},
        }

    @staticmethod
    def _aggregate(layer_results: list[ScoreResult]) -> float:
        if not layer_results:
            return 0.0
        return sum(r.score for r in layer_results) / len(layer_results)

    async def run_dataset_async(self, dataset: list[dict], experiment_name: str = "") -> EvalReport:
        """Scores a dataset concurrently. Each example must already carry an
        `output` field -- generating that output from a task backend is the
        runner's responsibility, keeping this pipeline scorer-only.
        """
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def process(example: dict) -> dict:
            async with semaphore:
                return await asyncio.to_thread(self.run_case, example.get("output", ""), example)

        cases = await asyncio.gather(*(process(example) for example in dataset))
        return self._build_report(list(cases), experiment_name)

    def run_dataset(self, dataset: list[dict], experiment_name: str = "") -> EvalReport:
        return asyncio.run(self.run_dataset_async(dataset, experiment_name=experiment_name))

    @staticmethod
    def _build_report(cases: list[dict], experiment_name: str) -> EvalReport:
        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        overall_score = (sum(c["overall_score"] for c in cases) / total) if total else 0.0
        failed_cases = [c for c in cases if not c["passed"]]

        return EvalReport(
            experiment_name=experiment_name,
            results=cases,
            overall_score=overall_score,
            pass_rate=(passed / total) if total else 0.0,
            total_cases=total,
            failed_cases=failed_cases,
        )
