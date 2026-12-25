from dataclasses import replace

import numpy as np
import pytest

from csp import aco
from csp.aco import ACOConfig, lookahead_gaps, solve_aco, transition_probabilities, update_pheromones
from csp.ga import GAConfig, group_crossover, order_crossover, solve_ga
from csp.packing import best_fit, validate_plan
from csp.problem import Instance, PartType
from csp.search import canonical_plan, score_loads


@pytest.fixture
def example():
    return Instance(10, (PartType(1, 6, 1), PartType(2, 5, 1), PartType(3, 3, 1), PartType(4, 2, 3)))


METHODS = [
    (solve_aco, ACOConfig(colony_size=5)),
    (solve_aco, ACOConfig(colony_size=5, lookahead=2)),
    (solve_ga, GAConfig(population_size=5)),
    (solve_ga, GAConfig(population_size=5, crossover="group")),
]


@pytest.mark.parametrize(("solver", "config"), METHODS, ids=["aco", "lookahead", "ox", "group"])
@pytest.mark.parametrize("budget", [1, 5, 12])
def test_valid_reproducible_runs_with_exact_budget(example, solver, config, budget):
    result = solver(example, config, seed=19, max_evals=budget)
    again = solver(example, config, seed=19, max_evals=budget)
    assert result == again
    assert score_loads(example.stock_length, validate_plan(example, result.best_plan)) == (result.B, result.D)
    assert result.fe == budget
    assert result.improvements[0].fe == 1
    assert all(
        old.fe < new.fe and (old.B, old.D) > (new.B, new.D)
        for old, new in zip(result.improvements, result.improvements[1:])
    )
    assert all(old.gbest >= new.gbest for old, new in zip(result.history, result.history[1:]))
    assert result.history[-1].fe == budget
    assert (result.history[-1].gbest, result.history[-1].D) == (result.B, result.D)
    assert [step.candidates for step in result.history] == [min(5, budget - fe) for fe in range(0, budget, 5)]
    assert result.history[-1].partial == (budget % 5 != 0)
    for step in result.history:
        assert (step.diversity is None) if solver is solve_aco else (0 < step.diversity <= 1)
        assert 0 <= step.seconds <= result.seconds


@pytest.mark.parametrize(("solver", "config"), METHODS, ids=["aco", "lookahead", "ox", "group"])
def test_one_part_counts_duplicate_candidates(solver, config):
    instance = Instance(10, (PartType(1, 6, 1),))
    result = solver(instance, config, seed=11, max_evals=12)
    assert result.best_plan == [[0]]
    assert validate_plan(instance, result.best_plan) == [6]
    assert (result.B, result.D, result.fe) == (1, 0, 12)
    assert [change.fe for change in result.improvements] == [1]
    assert all(step.mean_B == 1 for step in result.history)
    if solver is solve_ga:
        assert [step.diversity for step in result.history] == [1 / 5, 1 / 5, 1 / 2]


def test_zero_lookahead_reproduces_baseline(example, monkeypatch):
    base = ACOConfig(colony_size=4)
    modified = replace(base, lookahead=2)
    expected = solve_aco(example, base, seed=44, max_evals=18)

    def unexpected(*args):
        pytest.fail("Просмотр на один шаг выключен при lambda=0.")

    monkeypatch.setattr(aco, "lookahead_gaps", unexpected)
    assert solve_aco(example, replace(modified, lookahead=0), seed=44, max_evals=18) == expected


def test_one_step_lookahead_changes_probabilities():
    lengths = np.array([5, 3, 2])
    demand = np.array([1, 1, 3])
    order = np.argsort(lengths)
    base = ACOConfig()
    candidates, weights = transition_probabilities(lengths, demand, 4, 10, np.ones(3), base, order)
    np.testing.assert_array_equal(candidates, [1, 2])
    np.testing.assert_array_equal(lookahead_gaps(lengths, demand, 4, candidates, order), [1, 0])
    np.testing.assert_allclose(weights, [3 / 7, 4 / 7])
    _, modified = transition_probabilities(lengths, demand, 4, 10, np.ones(3), replace(base, lookahead=2), order)
    assert modified.sum() == pytest.approx(1)
    assert modified[1] > weights[1]


@pytest.mark.parametrize(("demand", "candidates", "expected"), [
    ([1, 1], [1], [1]), ([1, 2], [1], [0]), ([1, 0], [0], [0]),
])
def test_lookahead_uses_only_remaining_copies(demand, candidates, expected):
    lengths = np.array([2, 1])
    remaining = 2
    gaps = lookahead_gaps(lengths, np.array(demand), remaining, np.array(candidates), np.argsort(lengths))
    np.testing.assert_array_equal(gaps, expected)


def test_lookahead_matches_direct_search_with_ties():
    rng = np.random.default_rng(14)
    for _ in range(100):
        lengths = rng.integers(1, 11, size=7)
        demand = rng.integers(0, 4, size=7)
        remaining = rng.integers(1, 16)
        candidates = np.flatnonzero((demand > 0) & (lengths <= remaining))
        expected = []
        for chosen in candidates:
            unused = demand.copy()
            unused[chosen] -= 1
            space = remaining - lengths[chosen]
            expected.append(space - max(lengths[(unused > 0) & (lengths <= space)], default=0))
        np.testing.assert_array_equal(
            lookahead_gaps(lengths, demand, remaining, candidates, np.argsort(lengths)), expected,
        )


def test_pheromone_update_counts_pairs_and_remains_symmetric():
    pheromones = np.ones((3, 3))
    update_pheromones(pheromones, [[[0, 1, 2], [3]], [[0, 2], [1, 3]]], (0, 0, 1, 2), rho=0.2)
    np.testing.assert_allclose(pheromones, [[1.3, 2.3, 1.3], [2.3, 0.8, 0.8], [1.3, 0.8, 0.8]])
    np.testing.assert_array_equal(pheromones, pheromones.T)
    update_pheromones(pheromones, [[[0], [1], [2], [3]]], (0, 0, 1, 2), rho=1)
    np.testing.assert_array_equal(pheromones, np.full((3, 3), aco.PHEROMONE_FLOOR))


def test_crossovers_produce_different_children(example):
    first = [0, 1, 2, 3, 4, 5]
    second = [2, 5, 4, 3, 0, 1]
    stock = best_fit(example, first)[0]
    assert stock == [0, 2]
    assert order_crossover(first, second, 1, 4) == [4, 1, 2, 3, 0, 5]
    assert group_crossover(first, second, stock) == [0, 2, 5, 4, 3, 1]


def test_operators_keep_permutations_and_parent_objects():
    rng = np.random.default_rng(13)
    for _ in range(100):
        count = int(rng.integers(1, 35))
        lengths = rng.integers(1, 11, size=count)
        instance = Instance(10, tuple(PartType(i + 1, int(length), 1) for i, length in enumerate(lengths)))
        first, second = (rng.permutation(count).tolist() for _ in range(2))
        copies = first.copy(), second.copy()
        start, stop = sorted(rng.choice(count + 1, size=2, replace=False))
        for parent, partner in ((first, second), (second, first)):
            ox = order_crossover(parent, partner, start, stop)
            stocks = best_fit(instance, parent)
            stock = stocks[rng.integers(len(stocks))]
            group = group_crossover(parent, partner, stock)
            assert sorted(ox) == sorted(group) == list(range(count))
            assert ox[start:stop] == parent[start:stop]
            assert stock == group[:len(stock)]
            assert best_fit(instance, group)[0][:len(stock)] == stock
            ox.reverse()
            group.reverse()
        assert (first, second) == copies


def test_canonical_plan_ignores_order_and_interchangeable_ids(example):
    first = [[0, 3, 4], [1, 2, 5]]
    second = [[4, 2, 1], [5, 0, 3]]
    assert canonical_plan(example, first) == canonical_plan(example, second)
    assert canonical_plan(example, first) != canonical_plan(example, [[0, 2], [1, 3, 4], [5]])


def test_elitism_carries_score_and_skipped_crossover_copies_parents(monkeypatch):
    from csp import ga

    instance = Instance(10, (PartType(1, 6, 1), PartType(2, 5, 1), PartType(3, 3, 1), PartType(4, 2, 3)))
    selections = []

    def choose_first(population, size, rng):
        selections.append((population[0], population[0].order.copy()))
        return population[0]

    monkeypatch.setattr(ga, "_tournament", choose_first)
    result = solve_ga(instance, GAConfig(population_size=4, p_cross=0, p_mut=1), seed=14, max_evals=11)
    assert len(selections) == 8
    assert all(parent.order == original for parent, original in selections)
    assert result.fe == 11
