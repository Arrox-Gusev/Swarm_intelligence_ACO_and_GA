"""Перестановочный генетический алгоритм с двумя вариантами скрещивания."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.random import Generator

from .packing import Plan, best_fit
from .problem import Instance
from .search import Score, SearchResult, SearchTracker, canonical_plan


@dataclass(frozen=True, slots=True)
class GAConfig:
    population_size: int = 40
    tournament_size: int = 3
    p_cross: float = 0.9
    p_mut: float = 0.15
    crossover: Literal["ox", "group"] = "ox"

    def __post_init__(self) -> None:
        for size in (self.population_size, self.tournament_size):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ValueError("Размер популяции и турнира должен быть положительным целым числом.")
        if not 0 <= self.p_cross <= 1 or not 0 <= self.p_mut <= 1:
            raise ValueError("Вероятности скрещивания и мутации должны лежать в [0, 1].")
        if self.crossover not in ("ox", "group"):
            raise ValueError("Допустимые операторы скрещивания: ox и group.")


@dataclass(slots=True)
class _Individual:
    order: list[int]
    plan: Plan
    score: Score


def order_crossover(first: list[int], second: list[int], start: int, stop: int) -> list[int]:
    """Сохранить срез первого родителя и заполнить остальные позиции циклически."""
    segment = first[start:stop]
    included = set(segment)
    fill = [part_id for part_id in second[stop:] + second[:stop] if part_id not in included]
    tail_size = len(first) - stop
    return fill[tail_size:] + segment + fill[:tail_size]


def group_crossover(first: list[int], second: list[int], stock: list[int]) -> list[int]:
    """Поставить детали выбранной заготовки первыми и дописать остаток."""
    included = set(stock)
    return [part_id for part_id in first if part_id in included] + [
        part_id for part_id in second if part_id not in included
    ]


def _tournament(population: list[_Individual], size: int, rng: Generator) -> _Individual:
    indices = rng.integers(len(population), size=size)
    return min((population[index] for index in indices), key=lambda item: item.score)


def _select_stock(instance: Instance, plan: Plan, rng: Generator) -> list[int]:
    lengths = instance.part_lengths
    densest = sorted(plan, key=lambda stock: -sum(lengths[part_id] for part_id in stock))[:3]
    return densest[rng.integers(len(densest))]


def _mutate(order: list[int], probability: float, rng: Generator) -> None:
    if len(order) >= 2 and rng.random() < probability:
        first, second = rng.choice(len(order), size=2, replace=False)
        order[first], order[second] = order[second], order[first]


def solve_ga(instance: Instance, config: GAConfig, seed: int, max_evals: int) -> SearchResult:
    """Оценить начальную популяцию и потомков в рамках точного бюджета."""
    tracker = SearchTracker(instance, max_evals)
    rng = np.random.default_rng(seed)

    def evaluate(order: list[int]) -> _Individual:
        plan = best_fit(instance, order)
        return _Individual(order, plan, tracker.evaluate(plan))

    def record_group(evaluated: list[Score], retained: list[_Individual]) -> None:
        diversity = len({canonical_plan(instance, item.plan) for item in retained}) / len(retained)
        tracker.record_step(evaluated, config.population_size, diversity)

    population = [
        evaluate(rng.permutation(instance.part_count).tolist())
        for _ in range(min(config.population_size, tracker.remaining))
    ]
    record_group([item.score for item in population], population)

    while tracker.remaining:
        group_size = min(config.population_size, tracker.remaining)
        children = []
        while len(children) < group_size:
            first = _tournament(population, config.tournament_size, rng)
            second = _tournament(population, config.tournament_size, rng)
            cross = rng.random() < config.p_cross
            if cross and config.crossover == "ox":
                start, stop = sorted(rng.choice(instance.part_count + 1, size=2, replace=False))
            pairs = ((first, second), (second, first))
            for parent, partner in pairs[:min(2, group_size - len(children))]:
                if not cross:
                    order = parent.order.copy()
                elif config.crossover == "ox":
                    order = order_crossover(parent.order, partner.order, start, stop)
                else:
                    stock = _select_stock(instance, parent.plan, rng)
                    order = group_crossover(parent.order, partner.order, stock)
                _mutate(order, config.p_mut, rng)
                children.append(evaluate(order))

        evaluated = [item.score for item in children]
        elite = min(population, key=lambda item: item.score)
        worst = max(range(len(children)), key=lambda index: children[index].score)
        if elite.score < children[worst].score:
            children[worst] = elite
        population = children
        record_group(evaluated, population)

    return tracker.finish()
