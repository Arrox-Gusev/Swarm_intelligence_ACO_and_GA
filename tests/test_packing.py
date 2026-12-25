from pathlib import Path

import pytest

from csp.packing import (
    best_fit,
    best_fit_decreasing,
    first_fit,
    first_fit_decreasing,
    material_usage,
    validate_plan,
)
from csp.problem import Instance, PartType, read_instance


@pytest.fixture
def example():
    return Instance(10, (PartType(1, 6, 1), PartType(2, 5, 1), PartType(3, 3, 1), PartType(4, 2, 3)))


@pytest.mark.parametrize(
    ("plan", "message"),
    [
        ([[0], [1, 0]], "Заготовка 2: повтор ID 0, первое появление на заготовке 1"),
        ([[0, 3, 3]], "Заготовка 1: повтор ID 3"),
        ([[0, 3], [1, 2, 4]], r"пропущены ID \[5\].*тип 4: 2 из 3"),
        ([[0, 1]], "Заготовка 1: загрузка 11 превышает L=10"),
        ([[0], []], "Заготовка 2: пустая"),
        ([[-1]], "Заготовка 1: недопустимый ID -1"),
        ([[6]], "Заготовка 1: недопустимый ID 6"),
        ([[True]], "Заготовка 1: недопустимый ID True"),
        ([[1.0]], r"Заготовка 1: недопустимый ID 1\.0"),
    ],
)
def test_validator_reports_infeasibility(example, plan, message):
    with pytest.raises(ValueError, match=message):
        validate_plan(example, plan)


def test_teaching_example(example):
    ffd = first_fit_decreasing(example)
    assert ffd == [[0, 2], [1, 3, 4], [5]]
    assert validate_plan(example, ffd) == [9, 9, 2]

    order = [0, 3, 4, 1, 2, 5]
    bf = best_fit(example, iter(order))
    assert first_fit(example, order) == bf == [[0, 3, 4], [1, 2, 5]]
    assert validate_plan(example, bf) == [10, 10]
    assert example.lower_bound == 2
    assert material_usage(example, len(bf)) == (0, 1.0)


def test_best_fit_chooses_tighter_stock():
    instance = Instance(10, (PartType(1, 6, 1), PartType(2, 7, 1), PartType(3, 3, 1)))
    assert first_fit(instance, [0, 1, 2]) == [[0, 2], [1]]
    assert best_fit(instance, [0, 1, 2]) == [[0], [1, 2]]


def test_equal_lengths_of_different_types_and_best_fit_ties():
    instance = Instance(10, (PartType(1, 6, 1), PartType(2, 6, 1), PartType(3, 4, 2)))
    expected = [[0, 2], [1, 3]]
    assert first_fit_decreasing(instance) == best_fit_decreasing(instance) == expected
    assert best_fit(instance, [1, 0, 2, 3]) == [[1, 2], [0, 3]]
    assert validate_plan(instance, expected) == [10, 10]


@pytest.mark.parametrize("pack", [first_fit, best_fit])
@pytest.mark.parametrize("order", [[-1], [0, 0], [0, 1, 2]])
def test_decoder_requires_complete_permutation(example, pack, order):
    with pytest.raises(ValueError):
        pack(example, order)


def test_waescher_greedy_plans():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "Waescher_TEST0005.txt"
    instance = read_instance(path)
    for pack in (first_fit_decreasing, best_fit_decreasing):
        plan = pack(instance)
        loads = validate_plan(instance, plan)
        assert len(plan) == len(loads) == 29
        assert sum(loads) == 279935
        assert max(loads) <= 10000

    for count, waste in ((28, 65), (29, 10065)):
        assert material_usage(instance, count) == (waste, pytest.approx(279935 / (count * 10000)))
