import json

import pytest

import run_eval
from harness.runner import apply_overrides


# ---------- apply_overrides ----------


def test_apply_overrides_sets_nested_key():
    config = {"backends": {"judge": {"type": "claude"}}}
    apply_overrides(config, ["judge.type=ollama"])
    assert config["judge"]["type"] == "ollama"


def test_apply_overrides_creates_intermediate_dicts():
    config = {}
    apply_overrides(config, ["backends.judge.type=ollama"])
    assert config == {"backends": {"judge": {"type": "ollama"}}}


def test_apply_overrides_coerces_bool_int_float():
    config = {}
    apply_overrides(config, ["a.flag=true", "a.count=3", "a.threshold=0.65"])
    assert config["a"]["flag"] is True
    assert config["a"]["count"] == 3
    assert config["a"]["threshold"] == 0.65


def test_apply_overrides_leaves_unparseable_values_as_strings():
    config = {}
    apply_overrides(config, ["a.name=ollama"])
    assert config["a"]["name"] == "ollama"


def test_apply_overrides_rejects_missing_equals():
    with pytest.raises(ValueError, match="expected key.path=value"):
        apply_overrides({}, ["not-a-valid-override"])


# ---------- run_eval.compare ----------


def make_result_file(tmp_path, name, overall_score, pass_rate, results):
    path = tmp_path / name
    path.write_text(json.dumps({
        "experiment_name": name,
        "overall_score": overall_score,
        "pass_rate": pass_rate,
        "total_cases": len(results),
        "results": results,
        "failed_cases": [],
    }))
    return str(path)


def test_compare_prints_metric_deltas(tmp_path, capsys):
    path_a = make_result_file(tmp_path, "a.json", 0.7, 0.6, [{"id": "c1", "passed": True}])
    path_b = make_result_file(tmp_path, "b.json", 0.9, 0.8, [{"id": "c1", "passed": True}])

    run_eval.compare(path_a, path_b)

    out = capsys.readouterr().out
    assert "overall_score" in out
    assert "pass_rate" in out
    assert "no cases flipped" in out


def test_compare_reports_flipped_cases(tmp_path, capsys):
    path_a = make_result_file(tmp_path, "a.json", 0.5, 0.5, [{"id": "c1", "passed": False}])
    path_b = make_result_file(tmp_path, "b.json", 0.9, 1.0, [{"id": "c1", "passed": True}])

    run_eval.compare(path_a, path_b)

    out = capsys.readouterr().out
    assert "cases that flipped" in out
    assert "c1: False -> True" in out


# ---------- run_eval.main ----------


def test_main_compare_branch_calls_compare(monkeypatch):
    called = {}
    monkeypatch.setattr(run_eval, "compare", lambda a, b: called.update(a=a, b=b))
    run_eval.main(["--compare", "x.json", "y.json"])
    assert called == {"a": "x.json", "b": "y.json"}


def test_main_config_branch_calls_run_experiment(monkeypatch):
    called = {}

    def fake_run_experiment(config, tags=None, overrides=None):
        called.update(config=config, tags=tags, overrides=overrides)

    monkeypatch.setattr(run_eval, "run_experiment", fake_run_experiment)
    run_eval.main(["--config", "config/rust_concepts.yaml", "--tags", "beginner", "intermediate",
                   "--override", "judge.type=ollama"])

    assert called["config"] == "config/rust_concepts.yaml"
    assert called["tags"] == ["beginner", "intermediate"]
    assert called["overrides"] == ["judge.type=ollama"]


def test_main_requires_config_or_compare():
    with pytest.raises(SystemExit):
        run_eval.main([])
