import json
import time
from dataclasses import asdict
from pathlib import Path

from harness.result import EvalReport


class LocalReporter:
    """Writes results/{experiment_name}_{timestamp}.json and prints a summary table."""

    def __init__(self, results_dir: str = "results", print_table: bool = True):
        self.results_dir = Path(results_dir)
        self.print_table = print_table

    def report(self, eval_report: EvalReport) -> Path:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = self.results_dir / f"{eval_report.experiment_name}_{timestamp}.json"
        path.write_text(json.dumps(asdict(eval_report), indent=2, default=str))

        if self.print_table:
            self._print_table(eval_report)

        return path

    def _scorer_keys(self, eval_report: EvalReport) -> list[str]:
        keys: list[str] = []
        for result in eval_report.results:
            for key in result.get("scores", {}):
                if key not in keys:
                    keys.append(key)
        return keys

    def _print_table(self, eval_report: EvalReport) -> None:
        from rich.console import Console
        from rich.table import Table

        scorer_keys = self._scorer_keys(eval_report)
        table = Table(title=f"experiment: {eval_report.experiment_name}")
        table.add_column("#", justify="right")
        table.add_column("input (truncated)")
        for key in scorer_keys:
            table.add_column(key)
        table.add_column("overall")
        table.add_column("pass")

        for i, result in enumerate(eval_report.results, start=1):
            input_text = result.get("input") or ""
            truncated = input_text if len(input_text) <= 20 else input_text[:20] + "..."
            row = [str(i), truncated]
            for key in scorer_keys:
                score = result.get("scores", {}).get(key)
                row.append(f"{score['score']:.2f}" if score else "-")
            row.append(f"{result['overall_score']:.2f}")
            row.append("✅" if result["passed"] else "❌")
            table.add_row(*row)

        console = Console()
        console.print(table)
        console.print(
            f"overall score: {eval_report.overall_score:.2f}   "
            f"pass rate: {eval_report.pass_rate * 100:.0f}%   "
            f"cases: {eval_report.total_cases}"
        )
