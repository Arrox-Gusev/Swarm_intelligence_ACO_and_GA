"""Оценка плана, бюджет FE и история поиска."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import fmean
from time import perf_counter

from .packing import Plan, validate_plan
from .problem import Instance

Score = tuple[int, int]


def score_loads(stock_length: int, loads: Sequence[int]) -> Score:
    """Оценить план по числу заготовок и сумме остатков без наибольшего."""
    residuals = [stock_length - load for load in loads]
    return len(loads), sum(residuals) - max(residuals)


def canonical_plan(instance: Instance, plan: Plan) -> tuple[tuple[int, ...], ...]:
    """Представить план по типам, без учёта порядка заготовок и деталей."""
    types = instance.part_type_ids
    return tuple(sorted(tuple(sorted(types[part_id] for part_id in stock)) for stock in plan))


@dataclass(frozen=True, slots=True)
class Improvement:
    fe: int
    B: int
    D: int


@dataclass(frozen=True, slots=True)
class Step:
    step: int
    fe: int
    candidates: int
    partial: bool
    gbest: int
    D: int
    mean_B: float
    seconds: float = field(compare=False)
    diversity: float | None = None


@dataclass(frozen=True, slots=True)
class SearchResult:
    best_plan: Plan
    B: int
    D: int
    fe: int
    seconds: float = field(compare=False)
    improvements: tuple[Improvement, ...]
    history: tuple[Step, ...]


class SearchTracker:
    """Считать каждую оценку и сохранять самое раннее решение при равенстве."""

    def __init__(self, instance: Instance, max_evals: int) -> None:
        if not isinstance(max_evals, int) or isinstance(max_evals, bool) or max_evals < 1:
            raise ValueError("Бюджет FE должен быть положительным целым числом.")
        self.instance = instance
        self.max_evals = max_evals
        self.fe = 0
        self.best_plan: Plan = []
        self.improvements: list[Improvement] = []
        self.history: list[Step] = []
        self.started = perf_counter()

    @property
    def remaining(self) -> int:
        return self.max_evals - self.fe

    def evaluate(self, plan: Plan) -> Score:
        if not self.remaining:
            raise RuntimeError("Бюджет FE исчерпан.")
        lengths = self.instance.part_lengths
        loads = [sum(lengths[part_id] for part_id in stock) for stock in plan]
        score = score_loads(self.instance.stock_length, loads)
        self.fe += 1
        if not self.improvements or score < (self.improvements[-1].B, self.improvements[-1].D):
            self.improvements.append(Improvement(self.fe, *score))
            self.best_plan = [stock.copy() for stock in plan]
        return score

    def record_step(
        self, scores: Sequence[Score], group_size: int, diversity: float | None = None,
    ) -> None:
        best = self.improvements[-1]
        self.history.append(Step(
            step=len(self.history) + 1,
            fe=self.fe,
            candidates=len(scores),
            partial=len(scores) < group_size,
            gbest=best.B,
            D=best.D,
            mean_B=fmean(score[0] for score in scores),
            seconds=perf_counter() - self.started,
            diversity=diversity,
        ))

    def finish(self) -> SearchResult:
        seconds = perf_counter() - self.started
        loads = validate_plan(self.instance, self.best_plan)
        best = self.improvements[-1]
        if self.remaining or score_loads(self.instance.stock_length, loads) != (best.B, best.D):
            raise RuntimeError("Итог поиска не согласуется с бюджетом или проверенным планом.")
        return SearchResult(
            self.best_plan, best.B, best.D, self.fe, seconds, tuple(self.improvements), tuple(self.history),
        )
