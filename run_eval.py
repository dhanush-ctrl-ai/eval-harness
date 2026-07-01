#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from harness.runner import run_experiment


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Layered LLM eval harness")
    parser.add_argument("--config", help="Path to a YAML experiment config")
    parser.add_argument("--tags", nargs="+", help="Only run dataset cases matching any of these tags")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="key.path=value",
        help="Override a config value without editing YAML, e.g. --override judge.type=ollama",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("RESULT_A", "RESULT_B"),
        help="Compare two experiment result JSON files instead of running an eval",
    )
    return parser.parse_args(argv)


def compare(path_a: str, path_b: str) -> None:
    a = json.loads(Path(path_a).read_text())
    b = json.loads(Path(path_b).read_text())

    print(f"comparing {path_a} vs {path_b}")
    print(f"{'metric':<20}{'A':>12}{'B':>12}{'delta':>12}")
    for metric in ("overall_score", "pass_rate", "total_cases"):
        va, vb = a.get(metric, 0), b.get(metric, 0)
        print(f"{metric:<20}{va:>12.3f}{vb:>12.3f}{vb - va:>12.3f}")

    results_a = {r["id"]: r for r in a.get("results", [])}
    results_b = {r["id"]: r for r in b.get("results", [])}
    common_ids = sorted(set(results_a) & set(results_b))
    flips = [
        (case_id, results_a[case_id]["passed"], results_b[case_id]["passed"])
        for case_id in common_ids
        if results_a[case_id]["passed"] != results_b[case_id]["passed"]
    ]

    if flips:
        print("\ncases that flipped pass/fail:")
        for case_id, passed_a, passed_b in flips:
            print(f"  {case_id}: {passed_a} -> {passed_b}")
    else:
        print("\nno cases flipped pass/fail status")


def main(argv=None) -> None:
    args = parse_args(argv)

    if args.compare:
        compare(*args.compare)
        return

    if not args.config:
        raise SystemExit("--config is required unless using --compare")

    run_experiment(args.config, tags=args.tags, overrides=args.override)


if __name__ == "__main__":
    main()
