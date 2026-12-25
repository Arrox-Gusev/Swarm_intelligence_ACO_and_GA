import json

from csp.experiments import read_run, run_trial, series_specs
from csp.problem import Instance, PartType


def test_resume_only_reuses_complete_matching_runs(tmp_path):
    instance = Instance(10, (PartType(1, 6, 1), PartType(2, 4, 2)))
    spec = series_specs("test", (11,), max_evals=7, group_size=3)[0]
    first, saved = run_trial(instance, spec, tmp_path)
    assert not saved
    assert run_trial(instance, spec, tmp_path) == (first, True)
    assert read_run(instance, spec, tmp_path) == first
    assert first["result"]["fe"] == 7
    assert first["result"]["history"][-1]["partial"]

    record, = (tmp_path / "test").glob("*.json")
    first["result"]["history"].pop()
    record.write_text(json.dumps(first), encoding="utf-8")
    recovered, saved = run_trial(instance, spec, tmp_path)
    assert not saved
    assert recovered["result"]["history"][-1]["fe"] == 7

    different = series_specs("test", (11,), max_evals=8, group_size=3)[0]
    changed, saved = run_trial(instance, different, tmp_path)
    assert not saved
    assert changed["result"]["fe"] == 8
    assert len(list((tmp_path / "test").glob("*.json"))) == 2
