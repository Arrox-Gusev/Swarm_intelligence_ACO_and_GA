"""Независимая проверка планов и жадные алгоритмы раскроя."""

from collections import Counter
from collections.abc import Iterable, Sequence
from numbers import Integral

from .problem import Instance

Plan = list[list[int]]


def validate_plan(instance: Instance, plan: Sequence[Sequence[int]]) -> list[int]:
    """Вернуть нагрузки заготовок или сообщить первую ошибку плана."""
    locations: dict[int, int] = {}
    type_counts: Counter[int] = Counter()
    loads = []
    for number, stock in enumerate(plan, start=1):
        if len(stock) == 0:
            raise ValueError(f"Заготовка {number}: пустая.")
        load = 0
        for part_id in stock:
            if not _valid_id(instance, part_id):
                raise ValueError(f"Заготовка {number}: недопустимый ID {part_id!r}.")
            if part_id in locations:
                raise ValueError(
                    f"Заготовка {number}: повтор ID {part_id}, "
                    f"первое появление на заготовке {locations[part_id]}."
                )
            locations[part_id] = number
            type_counts[instance.part_type_ids[part_id]] += 1
            load += instance.part_lengths[part_id]
        if load > instance.stock_length:
            raise ValueError(f"Заготовка {number}: загрузка {load} превышает L={instance.stock_length}.")
        loads.append(load)

    missing = sorted(set(range(instance.part_count)) - locations.keys())
    wrong_demand = [
        f"тип {part.number}: {type_counts[part.number]} из {part.demand}"
        for part in instance.types
        if type_counts[part.number] != part.demand
    ]
    if missing or wrong_demand:
        raise ValueError(f"План: пропущены ID {missing}. Спрос: {'; '.join(wrong_demand)}.")
    return loads


def _valid_id(instance: Instance, part_id: object) -> bool:
    return isinstance(part_id, Integral) and not isinstance(part_id, bool) and 0 <= part_id < instance.part_count


def first_fit(instance: Instance, order: Iterable[int]) -> Plan:
    """Разместить каждую деталь на первой подходящей заготовке."""
    return _pack(instance, order, best=False)


def best_fit(instance: Instance, order: Iterable[int]) -> Plan:
    """Выбрать минимальный остаток после размещения, при равенстве — первую заготовку."""
    return _pack(instance, order, best=True)


def _pack(instance: Instance, order: Iterable[int], *, best: bool) -> Plan:
    plan: Plan = []
    remaining: list[int] = []
    seen: set[int] = set()
    for position, part_id in enumerate(order, start=1):
        if not _valid_id(instance, part_id):
            raise ValueError(f"Позиция {position}: недопустимый ID {part_id!r}.")
        part_id = int(part_id)
        if part_id in seen:
            raise ValueError(f"Позиция {position}: повтор ID {part_id}.")
        seen.add(part_id)
        length = instance.part_lengths[part_id]

        selected = None
        for index, space in enumerate(remaining):
            if space < length:
                continue
            if selected is None or space < remaining[selected]:
                selected = index
            if not best:
                break

        if selected is None:
            plan.append([part_id])
            remaining.append(instance.stock_length - length)
        else:
            plan[selected].append(part_id)
            remaining[selected] -= length

    if len(seen) != instance.part_count:
        missing = sorted(set(range(instance.part_count)) - seen)
        raise ValueError(f"Порядок деталей: пропущены ID {missing}.")
    return plan


def _decreasing_order(instance: Instance) -> list[int]:
    return sorted(range(instance.part_count), key=lambda part_id: (-instance.part_lengths[part_id], part_id))


def first_fit_decreasing(instance: Instance) -> Plan:
    """Выполнить First Fit после сортировки деталей по невозрастанию длины."""
    return first_fit(instance, _decreasing_order(instance))


def best_fit_decreasing(instance: Instance) -> Plan:
    """Выполнить Best Fit после сортировки деталей по невозрастанию длины."""
    return best_fit(instance, _decreasing_order(instance))


def material_usage(instance: Instance, stock_count: int) -> tuple[int, float]:
    """Вернуть суммарный отход и долю использованной длины при заданном B."""
    if stock_count < instance.lower_bound:
        raise ValueError("Число заготовок меньше нижней границы по длине.")
    capacity = stock_count * instance.stock_length
    return capacity - instance.total_length, instance.total_length / capacity
