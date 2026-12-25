"""Таблицы и графики для ноутбука с постановкой задачи."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .experiments import METHOD_LABELS
from .packing import Plan, material_usage, validate_plan
from .problem import Instance


def material_table(instance: Instance, stock_counts: Mapping[str, int]) -> pd.DataFrame:
    """Сопоставить число заготовок, отходы и использование материала."""
    rows = []
    for method, stock_count in stock_counts.items():
        waste, utilization = material_usage(instance, stock_count)
        rows.append((method, stock_count, waste, round(100 * utilization, 2)))
    return pd.DataFrame(rows, columns=["Значение", "Заготовки B", "Отходы W", "Использование, %"])


def model_size(instance: Instance, upper_bound: int) -> pd.DataFrame:
    """Посчитать переменные и две группы ограничений модели."""
    type_count = len(instance.types)
    return pd.DataFrame(
        [
            ("Целочисленные xᵢⱼ", type_count * upper_bound),
            ("Бинарные yⱼ", upper_bound),
            ("Равенства спроса", type_count),
            ("Ограничения вместимости", upper_bound),
        ],
        columns=["Элементы модели", "Количество"],
    )


def plan_table(instance: Instance, plan: Plan) -> pd.DataFrame:
    """Показать детали и остаток каждой проверенной заготовки."""
    loads = validate_plan(instance, plan)
    rows = []
    for number, (stock, load) in enumerate(zip(plan, loads), start=1):
        lengths = [instance.part_lengths[part_id] for part_id in stock]
        rows.append((number, stock, lengths, load, instance.stock_length - load))
    return pd.DataFrame(rows, columns=["Заготовка", "ID деталей", "Длины деталей", "Загрузка", "Остаток"])


def plot_lengths(instance: Instance) -> Axes:
    """Построить распределение длин всех отдельных деталей."""
    _, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.hist(instance.part_lengths, bins="auto", color="#19668c", edgecolor="white")
    ax.set(title="Распределение длин с учётом спроса", xlabel="Длина детали", ylabel="Число деталей")
    return ax


def plot_plan(instance: Instance, plan: Plan, method: str) -> Axes:
    """Показать детали и свободную часть каждой заготовки."""
    validate_plan(instance, plan)
    _, ax = plt.subplots(figsize=(11, max(3, 1.3 + 0.26 * len(plan))), layout="constrained")
    numbers = np.arange(1, len(plan) + 1)
    free_color = "#e2e7eb"
    part_color = "#19668c"
    ax.barh(numbers, instance.stock_length, height=0.72, color=free_color)
    for number, stock in enumerate(plan, start=1):
        segments = []
        start = 0
        for part_id in stock:
            length = instance.part_lengths[part_id]
            segments.append((start, length))
            start += length
        ax.broken_barh(segments, (number - 0.36, 0.72), facecolors=part_color, edgecolors="white", linewidth=0.65)

    ax.set(
        title=f"План раскроя {method} · {len(plan)} заготовок",
        xlabel="Положение вдоль заготовки",
        ylabel="Номер заготовки",
        xlim=(0, instance.stock_length),
        yticks=numbers,
    )
    ax.set_ylim(len(plan) + 0.65, 0.35)
    ax.legend(
        handles=[Patch(color=part_color, label="Детали"), Patch(color=free_color, label="Свободная часть")],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncols=2,
    )
    return ax


def pilot_table(records: list[dict]) -> pd.DataFrame:
    """Показать итог и шаг первого достижения итогового числа заготовок."""
    rows = []
    for record in records:
        manifest, result = record["manifest"], record["result"]
        last = result["history"][-1]
        first_fe = next(change["fe"] for change in result["improvements"] if change["B"] == result["B"])
        rows.append({
            "Метод": METHOD_LABELS[manifest["method"]],
            "Seed": manifest["seed"],
            "B": result["B"],
            "D": result["D"],
            "FE": result["fe"],
            "Первый FE итогового B": first_fe,
            "Последнее среднее B": round(last["mean_B"], 3),
            "Разнообразие GA": round(last["diversity"], 3) if last["diversity"] is not None else "—",
            "Время, с": round(result["seconds"], 3),
        })
    return pd.DataFrame(rows)


def pilot_runtime_projection(records: list[dict], planned_fe_per_method: int) -> pd.DataFrame:
    """Экстраполировать время поиска по средним секундам на FE."""
    rows = []
    for method, label in METHOD_LABELS.items():
        results = [record["result"] for record in records if record["manifest"]["method"] == method]
        seconds = sum(result["seconds"] for result in results)
        rate = seconds / sum(result["fe"] for result in results)
        rows.append((label, round(seconds, 3), round(planned_fe_per_method * rate / 60, 2)))
    table = pd.DataFrame(rows, columns=["Метод", "Пилот, с", "Прогноз, мин"])
    table.loc[len(table)] = ["Всего", *table.iloc[:, 1:].sum().round(3)]
    return table


def plot_pilot(records: list[dict]) -> None:
    """Показать динамику лучшей пары (B, D) для каждого seed пилота."""
    seeds = sorted({record["manifest"]["seed"] for record in records})
    fig, axes = plt.subplots(
        2, len(seeds), figsize=(5 * len(seeds), 6), sharex="col", sharey="row", layout="constrained", squeeze=False,
    )
    styles = {
        "aco": ("#19668c", "-"),
        "aco_lookahead": ("#19668c", "--"),
        "ga": ("#9b440a", "-"),
        "ga_group": ("#9b440a", ":"),
    }
    for (top, bottom), seed in zip(axes.T, seeds):
        by_method = {
            record["manifest"]["method"]: record["result"]
            for record in records
            if record["manifest"]["seed"] == seed
        }
        for method, label in METHOD_LABELS.items():
            result = by_method[method]
            changes = result["improvements"]
            fes = [row["fe"] for row in changes] + [result["fe"]]
            color, style = styles[method]
            for ax, metric in ((top, "B"), (bottom, "D")):
                values = [row[metric] for row in changes] + [result[metric]]
                ax.step(fes, values, where="post", color=color, linestyle=style, label=label)
        top.set(title=f"Seed {seed}")
        top.yaxis.set_major_locator(MaxNLocator(integer=True))
        bottom.set(xlabel="Накопленные FE")
    axes[0, 0].set_ylabel("Лучшее число заготовок")
    axes[1, 0].set_ylabel("D лучшего плана")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
