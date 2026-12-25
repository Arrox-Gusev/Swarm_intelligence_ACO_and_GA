from collections import Counter

import numpy as np

from csp.study import DESIGNS, study_specs
from csp.study_analysis import bootstrap_mean_difference, last_values


def test_full_protocol_budget_and_unique_configurations():
    specs = study_specs(DESIGNS["full"])
    assert len(specs) == len(set(specs)) == 220
    assert sum(spec.max_evals for spec in specs) == 304_000
    final = [spec for spec in specs if spec.series == "final"]
    sensitivity = [spec for spec in specs if spec.series == "sensitivity"]
    assert set(Counter(spec.method for spec in final).values()) == {20}
    assert {spec.seed for spec in final} == set(range(1001, 1021))
    assert {spec.max_evals for spec in final} == {2400}
    cells = Counter((spec.method, spec.config) for spec in sensitivity)
    assert len(cells) == 28 and set(cells.values()) == {5}
    assert len(sensitivity) == 140
    assert {spec.seed for spec in sensitivity} == set(range(101, 106))
    assert {spec.max_evals for spec in sensitivity} == {800}


def test_fe_grid_uses_only_preceding_improvements():
    events = [{"fe": 1, "B": 32}, {"fe": 4, "B": 31}, {"fe": 7, "B": 29}]
    np.testing.assert_array_equal(last_values(events, np.arange(8)), [np.nan, 32, 32, 32, 31, 31, 31, 29])


def test_paired_interval_is_reproducible_and_skips_constant_differences():
    assert bootstrap_mean_difference(np.zeros(20)) is None
    differences = np.array([-1, -1, 0, 1, -1, 0])
    interval = bootstrap_mean_difference(differences)
    assert interval == bootstrap_mean_difference(differences)
    assert interval[0] < differences.mean() < interval[1]
