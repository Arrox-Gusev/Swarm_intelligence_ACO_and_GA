"""Ant System для раскроя с необязательным просмотром на один шаг."""

from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from .packing import Plan
from .problem import Instance
from .search import SearchResult, SearchTracker

PHEROMONE_FLOOR = 1e-12


@dataclass(frozen=True, slots=True)
class ACOConfig:
    colony_size: int = 40
    alpha: float = 1.0
    beta: float = 2.0
    rho: float = 0.2
    lookahead: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.colony_size, int) or isinstance(self.colony_size, bool) or self.colony_size < 1:
            raise ValueError("Размер колонии должен быть положительным целым числом.")
        if any(not isfinite(value) or value < 0 for value in (self.alpha, self.beta, self.lookahead)):
            raise ValueError("alpha, beta и lambda должны быть конечными неотрицательными числами.")
        if not 0 <= self.rho <= 1:
            raise ValueError("rho должна лежать в [0, 1].")


def lookahead_gaps(
    lengths: NDArray, demand: NDArray, remaining: int, candidates: NDArray, length_order: NDArray,
) -> NDArray:
    """Найти остаток после воображаемого размещения каждой допустимой детали и её пары."""
    available = length_order[demand[length_order] > 0]
    spaces = remaining - lengths[candidates]
    indices = np.searchsorted(lengths[available], spaces, side="right") - 1
    # Нулевая позиция заменяет отсутствующую подходящую длину.
    types = np.concatenate(([-1], available))
    positions = indices + 1
    last_copy = (types[positions] == candidates) & (demand[candidates] == 1)
    positions -= last_copy
    next_lengths = np.concatenate(([0], lengths[available]))[positions]
    return spaces - next_lengths


def transition_probabilities(
    lengths: NDArray, demand: NDArray, remaining: int, stock_length: int,
    trail_means: NDArray, config: ACOConfig, length_order: NDArray,
) -> tuple[NDArray, NDArray]:
    """Вернуть индексы допустимых типов и их нормированные вероятности."""
    candidates = np.flatnonzero((demand > 0) & (lengths <= remaining))
    if not candidates.size:
        return candidates, np.empty(0)
    eta = lengths[candidates] / stock_length
    if config.lookahead:
        gaps = lookahead_gaps(lengths, demand, remaining, candidates, length_order)
        eta *= 1 + config.lookahead / (1 + gaps / (0.005 * stock_length))
    # Вычитание максимума в логарифмах сохраняет относительные веса.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        log_weights = np.log(demand[candidates]) + config.alpha * np.log(trail_means[candidates])
        log_weights += config.beta * np.log(eta)
        weights = np.exp(log_weights - log_weights.max())
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        return candidates, np.full(candidates.size, 1 / candidates.size)
    return candidates, weights / total


def update_pheromones(pheromones: NDArray, plans: list[Plan], type_indices: tuple[int, ...], rho: float) -> None:
    """Испарить следы и добавить вклад всех неупорядоченных пар с Q=1."""
    pheromones *= 1 - rho
    for plan in plans:
        deposit = 1 / len(plan)
        for stock in plan:
            stock_types = [type_indices[part_id] for part_id in stock]
            for first, second in combinations(stock_types, 2):
                pheromones[first, second] += deposit
                if first != second:
                    pheromones[second, first] += deposit
    np.maximum(pheromones, PHEROMONE_FLOOR, out=pheromones)


def solve_aco(instance: Instance, config: ACOConfig, seed: int, max_evals: int) -> SearchResult:
    """Выполнить ровно max_evals оценок муравьёв."""
    tracker = SearchTracker(instance, max_evals)
    rng = np.random.default_rng(seed)
    lengths = np.array([part.length for part in instance.types])
    length_order = np.argsort(lengths, kind="stable")
    demand = np.array([part.demand for part in instance.types])
    first_ids = np.cumsum(demand) - demand
    type_indices = tuple(number - 1 for number in instance.part_type_ids)
    pheromones = np.ones((len(lengths), len(lengths)))

    while tracker.remaining:
        colony = []
        scores = []
        for _ in range(min(config.colony_size, tracker.remaining)):
            plan = []
            stock = []
            remaining = instance.stock_length
            unused = demand.copy()
            next_ids = first_ids.copy()
            trail_sums = np.zeros(len(lengths))
            placed = 0
            while placed < instance.part_count:
                means = trail_sums / len(stock) if stock else np.ones(len(lengths))
                candidates, probabilities = transition_probabilities(
                    lengths, unused, remaining, instance.stock_length, means, config, length_order,
                )
                if not candidates.size:
                    plan.append(stock)
                    stock = []
                    remaining = instance.stock_length
                    trail_sums.fill(0)
                    continue
                chosen = rng.choice(candidates, p=probabilities)
                stock.append(int(next_ids[chosen]))
                next_ids[chosen] += 1
                unused[chosen] -= 1
                remaining -= lengths[chosen]
                trail_sums += pheromones[:, chosen]
                placed += 1
            plan.append(stock)
            colony.append(plan)
            scores.append(tracker.evaluate(plan))
        update_pheromones(pheromones, colony, type_indices, config.rho)
        tracker.record_step(scores, config.colony_size)
    return tracker.finish()
