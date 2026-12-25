"""Рисунки отчёта с единой кодировкой методов."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .experiments import METHOD_LABELS
from .reporting import plot_plan
from .study import PARAMETERS
from .study_analysis import PAIRS, PARAMETER_LABELS, StudyAnalysis

STYLES = {
    "aco": ("#175675", "-"),
    "aco_lookahead": ("#227da8", "--"),
    "ga": ("#a64b0b", "-."),
    "ga_group": ("#bd741d", ":"),
}
SHORT_LABELS = {"aco": "ACO", "aco_lookahead": "ACO с просмотром", "ga": "GA с OX", "ga_group": "GA с группой"}


def _save(figure: Figure, directory: Path, filename: str) -> Figure:
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{filename}.png", dpi=190)
    return figure


def _legend(figure, ax, columns: int = 2) -> None:
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=columns, fontsize=9)


def _band(ax, x, values, method: str, *, steps: bool = False) -> np.ndarray:
    low, median, high = np.quantile(values, (.25, .5, .75), axis=0)
    color, linestyle = STYLES[method]
    ax.fill_between(x, low, high, color=color, alpha=.15, step="post" if steps else None, linewidth=0)
    ax.plot(x, median, color=color, linestyle=linestyle, label=METHOD_LABELS[method],
            drawstyle="steps-post" if steps else "default")
    return median


def plot_convergence(study: StudyAnalysis, directory: Path, *, by_fe: bool) -> Figure:
    """Показать медиану и межквартильную полосу gbest четырёх методов."""
    fig, ax = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    if by_fe:
        x = np.arange(1, study.design.final_budget + 1)
        arrays = {method: study.fe_arrays(method, x) for method in STYLES}
        xlabel, name = "Накопленные оценки, FE", "gbest_fe"
    else:
        arrays = {method: study.step_arrays(method, "gbest") for method in STYLES}
        x = np.arange(1, arrays["aco"].shape[1] + 1)
        xlabel, name = "Номер шага", "gbest_steps"

    ax.axhline(study.optimum, color="#20242b", linestyle="--", linewidth=1, label=f"Оптимум BPPLIB · {study.optimum}")
    ax.axhline(len(study.ffd), color="#737b86", linestyle=":", linewidth=1.5, label=f"FFD · {len(study.ffd)}")
    medians = [_band(ax, x, values, method, steps=True) for method, values in arrays.items()]
    if np.all(np.array(medians) == medians[0]):
        ax.text(.5, .89, "Медианы четырёх методов совпадают", transform=ax.transAxes, ha="center")
    ax.set(xlabel=xlabel, ylabel="Лучшее число заготовок", xlim=(x[0], x[-1]))
    ax.set_ylim(study.optimum - .3, max(array.max() for array in arrays.values()) + .4)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=.25)
    _legend(fig, ax, columns=3)
    return _save(fig, directory, name)


def plot_thresholds(study: StudyAnalysis, directory: Path) -> Figure:
    """Показать доли запусков, достигших порогов, от первого FE."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    x = np.arange(1, study.design.final_budget + 1)
    for threshold, ax in zip((29, 28), axes):
        for method, (color, linestyle) in STYLES.items():
            hits = study.first_hits(method, threshold)
            reached = (hits[:, None] <= x).mean(axis=0)
            ax.step(x, reached, where="post", color=color, linestyle=linestyle, label=METHOD_LABELS[method])
        ax.set(title=f"B ≤ {threshold}", xlabel="Накопленные оценки, FE", xscale="log", xlim=(1, x[-1]), ylim=(-.04, 1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Доля достигших порога")
    _legend(fig, axes[0])
    return _save(fig, directory, "attainment")


def plot_sensitivity(study: StudyAnalysis, directory: Path, family: str) -> Figure:
    """Сопоставить среднее B и медиану D при B=29 на однопараметрических срезах."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), sharex="col", sharey="row", layout="constrained")
    for parameter, (top, bottom) in zip(PARAMETERS[family.lower()], axes.T):
        for method, marker in zip(PAIRS[family], ("o", "x")):
            color, linestyle = STYLES[method]
            data = study.sensitivity_points(method, parameter)
            for ax, field in ((top, "mean"), (bottom, "D29")):
                ax.plot(data["value"], data[field], label=METHOD_LABELS[method], color=color, linestyle=linestyle,
                        marker=marker, markerfacecolor="none", markersize=6)
            bottom.set_xticks(data["value"], [f"{value:g}".replace(".", ",") for value in data["value"]])
        top.set_title(PARAMETER_LABELS[parameter])
        for ax in (top, bottom):
            ax.grid(alpha=.25)
    axes[0, 0].set_ylabel("Среднее число заготовок")
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    if all(float(line.get_ydata().max()) == 29 for panel in axes[0] for line in panel.lines) and all(
        float(line.get_ydata().min()) == 29 for panel in axes[0] for line in panel.lines
    ):
        axes[0, 0].set_ylim(28.8, 29.2)
    axes[1, 0].set_ylabel("Медиана D при B = 29")
    _legend(fig, axes[0, 0])
    return _save(fig, directory, f"sensitivity_{family.lower()}")


def plot_dynamics(study: StudyAnalysis, directory: Path, family: str) -> Figure:
    """Показать среднее B группы и разнообразие в GA по шагам."""
    fields = [("mean_B", "Среднее число заготовок")]
    if family == "GA":
        fields.append(("diversity", "Доля различных планов"))
    fig, axes = plt.subplots(1, len(fields), figsize=(10 if family == "GA" else 7.5, 4.1),
                             sharex=True, layout="constrained", squeeze=False)
    for (field, label), ax in zip(fields, axes[0]):
        for method in PAIRS[family]:
            values = study.step_arrays(method, field)
            _band(ax, np.arange(1, values.shape[1] + 1), values, method)
        if field == "diversity":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.set_ylim(0, 1.05)
        ax.set(xlabel="Номер шага", ylabel=label)
        ax.grid(alpha=.2)
    _legend(fig, axes[0, 0])
    return _save(fig, directory, f"dynamics_{family.lower()}")


def plot_distribution(study: StudyAnalysis, directory: Path) -> Figure:
    """Показать частоты дискретного B раздельно по методам."""
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.5), sharex=True, sharey=True, layout="constrained")
    counts = range(study.optimum, max(len(study.ffd), study.totals["B"].max()) + 1)
    for method, ax in zip(STYLES, axes.flat):
        values = [sum(row["B"] == stock_count for row in study.final[method]) for stock_count in counts]
        color, _ = STYLES[method]
        bars = ax.bar(list(counts), values, color=color, width=.58)
        ax.bar_label(bars, padding=3)
        ax.set(title=METHOD_LABELS[method], xticks=list(counts), ylim=(0, len(study.final[method]) * 1.18))
        ax.grid(axis="y", alpha=.2)
    for ax in axes[1]:
        ax.set_xlabel("Итоговое число заготовок")
    for ax in axes[:, 0]:
        ax.set_ylabel("Число запусков")
    return _save(fig, directory, "distribution")


def plot_times(study: StudyAnalysis, directory: Path) -> Figure:
    """Сопоставить медианы, квартили и разброс времени оптимизации."""
    fig, ax = plt.subplots(figsize=(8.6, 4.3), layout="constrained")
    samples = [[row["seconds"] for row in study.final[method]] for method in STYLES]
    boxes = ax.boxplot(samples, patch_artist=True, medianprops={"color": "#262b32"}, showfliers=False)
    for index, (method, values, box) in enumerate(zip(STYLES, samples, boxes["boxes"]), start=1):
        color, _ = STYLES[method]
        box.set(facecolor=color, alpha=.4)
        ax.scatter(np.full(len(values), index), values, color=color, alpha=.5, s=11, zorder=3)
    ax.set(yscale="log", ylabel="Время оптимизации, с (логарифмическая шкала)",
           xticks=np.arange(1, len(STYLES) + 1), xticklabels=list(SHORT_LABELS.values()))
    ax.grid(axis="y", which="both", alpha=.25)
    return _save(fig, directory, "runtime")


def plot_best(study: StudyAnalysis, directory: Path) -> Figure:
    """Использовать общую схему раскроя и подписать источник лучшего плана."""
    ax = plot_plan(study.instance, study.best_plan, study.best_title)
    return _save(ax.get_figure(), directory, "best_plan")
