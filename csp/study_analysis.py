"""Таблицы и численные интерпретации итогового отчёта."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .experiments import BENCHMARK_PATH, DEFAULT_CONFIGS, METHOD_LABELS
from .packing import best_fit_decreasing, first_fit_decreasing, validate_plan
from .problem import WAESCHER_TEST0005_OPTIMUM, read_instance
from .study import DESIGNS, PARAMETERS, load_study

PAIRS = {"ACO": ("aco", "aco_lookahead"), "GA": ("ga", "ga_group")}
PARAMETER_LABELS = {
    "colony_size": "Размер колонии", "population_size": "Размер популяции",
    "beta": "β", "rho": "ρ", "p_mut": "Вероятность мутации", "p_cross": "Вероятность скрещивания",
}
FE_CHECKPOINTS = (1, 40, 80, 400, 800, 1600, 2400)


def last_values(events: list[dict], grid: np.ndarray) -> np.ndarray:
    """На каждом FE брать последнее уже наблюдавшееся gbest."""
    indices = np.searchsorted([row["fe"] for row in events], grid, side="right") - 1
    best = np.array([row["B"] for row in events])
    return np.where(indices >= 0, best[np.maximum(0, indices)], np.nan)


def bootstrap_mean_difference(differences: np.ndarray) -> tuple[float, float] | None:
    """Оценить интервал средней разности по повторным выборкам пар."""
    if np.all(differences == differences[0]):
        return None
    rng = np.random.default_rng(2026)
    sampled = rng.choice(differences, size=(10_000, len(differences)), replace=True)
    low, high = np.quantile(sampled.mean(axis=1), (0.025, 0.975))
    return float(low), float(high)


class StudyAnalysis:
    """Проверенные записи, сгруппированные для таблиц и графиков."""

    def __init__(self, root: Path) -> None:
        self.instance = read_instance(root / BENCHMARK_PATH)
        directory = root / "results" / "full"
        self.design = DESIGNS["full"]
        self.records = load_study(self.instance, directory, self.design)
        self.environment = json.loads((directory / "environment.json").read_text(encoding="utf-8"))
        self.optimum = WAESCHER_TEST0005_OPTIMUM
        self.ffd = first_fit_decreasing(self.instance)
        self.bfd = best_fit_decreasing(self.instance)
        validate_plan(self.instance, self.ffd)
        validate_plan(self.instance, self.bfd)
        self.final = {
            method: [row["result"] | {"seed": row["manifest"]["seed"]} for row in self.records
                     if row["manifest"]["series"] == "final" and row["manifest"]["method"] == method]
            for method in DEFAULT_CONFIGS
        }
        self.totals = pd.DataFrame([
            {"method": method} | {field: row[field] for field in ("seed", "B", "D", "seconds", "fe")}
            for method, rows in self.final.items() for row in rows
        ])
        self.best_record = min(self.records, key=lambda row: (
            row["result"]["B"], row["result"]["D"], row["manifest"]["series"] != "final",
            row["manifest"]["method"], row["manifest"]["seed"],
        ))

    @property
    def best_plan(self) -> list[list[int]]:
        return self.best_record["result"]["best_plan"]

    @property
    def best_title(self) -> str:
        manifest = self.best_record["manifest"]
        series = {"final": "финальная серия", "sensitivity": "чувствительность"}[manifest["series"]]
        return f"{METHOD_LABELS[manifest['method']]}, seed {manifest['seed']} ({series})"

    def brief(self) -> str:
        optima = sum(row["result"]["B"] == self.optimum for row in self.records)
        spread = "; ".join(f"{METHOD_LABELS[name]} — {min(row['B'] for row in results)}"
                           for name, results in self.final.items())
        total_fe = f"{sum(row['result']['fe'] for row in self.records):,}".replace(",", " ")
        return (
            f"**Резюме.** Проверено {len(self.records)} прогонов и {total_fe} FE. "
            f"Лучшие значения финальной серии: {spread}. Во всём исследовании опубликованный "
            f"оптимум {self.optimum} достигнут в {optima} запусках. "
            f"Лучший собственный план использует {len(self.best_plan)} заготовок."
        )

    def environment_table(self) -> pd.DataFrame:
        fields = {"ОС": self.environment["os"], "Процессор": self.environment["processor"],
                  "Python": self.environment["python"]} | self.environment["libraries"]
        return pd.DataFrame(fields.items(), columns=["Компонент", "Версия или модель"])

    def quality_table(self) -> pd.DataFrame:
        rows = []
        for method, group in self.totals.groupby("method", sort=False):
            values = group["B"]
            attained = int((values == self.optimum).sum())
            rows.append((
                METHOD_LABELS[method], len(group), values.min(), values.mean(), values.median(), values.std(ddof=1),
                values.max(), values.quantile(0.75) - values.quantile(0.25), attained, 100 * attained / len(group),
                100 * (values.mean() - self.optimum) / self.optimum,
            ))
        return pd.DataFrame(rows, columns=[
            "Метод", "Запуски", "Мин. B", "Среднее B", "Медиана B", "SD B", "Макс. B", "IQR B",
            "Оптимумы", "Оптимумы, %", "Средний разрыв, %",
        ]).round(3)

    def time_table(self) -> pd.DataFrame:
        rows = []
        for method, group in self.totals.groupby("method", sort=False):
            seconds = group["seconds"]
            rows.append((METHOD_LABELS[method], group["fe"].iloc[0], group["fe"].sum(),
                         seconds.min(), seconds.quantile(.25), seconds.median(), seconds.quantile(.75), seconds.max()))
        return pd.DataFrame(rows, columns=[
            "Метод", "FE на запуск", "Суммарные FE", "Мин., с", "Q1, с", "Медиана, с", "Q3, с", "Макс., с",
        ]).round(3)

    def pair_table(self, family: str) -> pd.DataFrame:
        base, modified = PAIRS[family]
        pairs = self.totals[self.totals["method"].isin((base, modified))].pivot(
            index="seed", columns="method", values="B",
        )
        difference = (pairs[modified] - pairs[base]).to_numpy()
        interval = bootstrap_mean_difference(difference)
        return pd.DataFrame([{
            "Модификация": METHOD_LABELS[modified], "Пар seed": len(difference),
            "Выигрыши": int((difference < 0).sum()), "Ничьи": int((difference == 0).sum()),
            "Проигрыши": int((difference > 0).sum()), "Среднее ΔB": difference.mean(),
            "95% интервал": f"[{interval[0]:.3f}; {interval[1]:.3f}]" if interval is not None else "—",
        }]).round(3)

    def pair_comment(self, family: str) -> str:
        base, modified = PAIRS[family]
        base_runs = self.totals[self.totals["method"] == base].set_index("seed")
        mod_runs = self.totals[self.totals["method"] == modified].set_index("seed")
        delta = mod_runs["B"] - base_runs["B"]
        same = delta == 0
        base_sd, mod_sd = base_runs["B"].std(), mod_runs["B"].std()
        base_time, mod_time = base_runs["seconds"].median(), mod_runs["seconds"].median()
        text = (
            f"У {family} среднее ΔB = {delta.mean():+.3f}. "
            f"Модификация выиграла в {(delta < 0).sum()} парах, сравнялась в {same.sum()} и уступила "
            f"в {(delta > 0).sum()}. SD по B изменилось с {base_sd:.3f} до {mod_sd:.3f}. "
            f"Медианы времени составили {base_time:.3f} и {mod_time:.3f} с "
            f"(модификация / база = {mod_time / base_time:.2f})."
        )
        if same.all():
            text += " Итоговые B совпали для всех пар; средняя разность равна нулю и интервал неинформативен."
        if same.any():
            delta_d = mod_runs.loc[same, "D"] - base_runs.loc[same, "D"]
            text += f" В {same.sum()} парах с одинаковым B медиана ΔD = {delta_d.median():+.1f}."
        return text

    def conditional_d_table(self) -> pd.DataFrame:
        rows = []
        for (method, stock_count), group in self.totals.groupby(["method", "B"], sort=False):
            values = group["D"]
            rows.append((METHOD_LABELS[method], stock_count, len(group), values.median(),
                         values.quantile(.25), values.quantile(.75)))
        return pd.DataFrame(rows, columns=["Метод", "B", "Запуски", "Медиана D", "Q1 D", "Q3 D"]).round(2)

    def first_hits(self, method: str, threshold: int) -> np.ndarray:
        return np.array([
            next((event["fe"] for event in result["improvements"] if event["B"] <= threshold), np.nan)
            for result in self.final[method]
        ])

    def threshold_tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        rates, first = [], []
        for method in self.final:
            for threshold in (29, 28):
                hits = self.first_hits(method, threshold)
                observed = hits[np.isfinite(hits)]
                labels = {"Метод": METHOD_LABELS[method], "Порог B ≤": threshold}
                rates.append(labels | {f"К {fe} FE, %": 100 * np.mean(hits <= fe) for fe in FE_CHECKPOINTS})
                first.append(labels | {
                    "Достигли": len(observed),
                    "Всего": len(hits),
                    "Первый FE, мин.": int(observed.min()) if len(observed) else "—",
                    "Первый FE, мед.": float(np.median(observed)) if len(observed) else "—",
                    "Первый FE, макс.": int(observed.max()) if len(observed) else "—",
                })
        return pd.DataFrame(rates).round(2), pd.DataFrame(first)

    def sensitivity_points(self, method: str, parameter: str) -> pd.DataFrame:
        family = method.split("_", maxsplit=1)[0]
        rows = []
        for value in PARAMETERS[family][parameter]:
            config = vars_for_parameter(method, parameter, value)
            selected = [record["result"] for record in self.records
                        if record["manifest"]["series"] == "sensitivity" and record["manifest"]["method"] == method
                        and record["manifest"]["config"] == config]
            b = np.array([result["B"] for result in selected])
            d = [result["D"] for result in selected if result["B"] == 29]
            rows.append((value, len(b), b.min(), b.mean(), b.max(), int((b == self.optimum).sum()),
                         float(np.median(d)) if d else np.nan))
        return pd.DataFrame(rows, columns=["value", "n", "best", "mean", "worst", "optima", "D29"])

    def step_arrays(self, method: str, field: str) -> np.ndarray:
        return np.array([[step[field] for step in row["history"]] for row in self.final[method]])

    def fe_arrays(self, method: str, grid: np.ndarray) -> np.ndarray:
        return np.array([last_values(row["improvements"], grid) for row in self.final[method]])

    def dynamics_comment(self, family: str) -> str:
        notes = []
        for method in PAIRS[family]:
            average = np.median(self.step_arrays(method, "mean_B"), axis=0)
            text = f"{METHOD_LABELS[method]}: медиана среднего B по шагам 1 и {len(average)} — {average[0]:.3f} и {average[-1]:.3f}"
            if family == "GA":
                diversity = np.median(self.step_arrays(method, "diversity"), axis=0)
                text += f", медианное разнообразие — {100 * diversity[0]:.1f}% и {100 * diversity[-1]:.1f}%"
            notes.append(text + ".")
        explanation = (
            "Повторное усиление удачных сочетаний могло уплотнить планы муравьёв. "
            "Вклад этого механизма отдельно не измерялся." if family == "ACO" else
            "Отбор, копирование групп и элитизм могут сокращать разнообразие. "
            "Вклад каждого оператора отдельно не измерялся."
        )
        return " ".join(notes + [explanation])

    def sensitivity_comment(self, family: str) -> str:
        notes = []
        for parameter in PARAMETERS[family.lower()]:
            descriptions = []
            for method in PAIRS[family]:
                points = self.sensitivity_points(method, parameter)
                text = f"{METHOD_LABELS[method]} — среднее B {points['mean'].min():.2f}–{points['mean'].max():.2f}"
                if points["D29"].notna().any():
                    lightest = points.loc[points["D29"].idxmin()]
                    text += f", минимум медианы D при B=29 равен {lightest['D29']:.1f} в точке {lightest['value']:g}"
                descriptions.append(text)
            notes.append(f"**{PARAMETER_LABELS[parameter]}**. " + "; ".join(descriptions) + ".")
        explanation = (
            "При одинаковом бюджете размер колонии меняет частоту обновления феромона, "
            "а β и ρ — силу предпочтения и скорость забывания." if family == "ACO" else
            "При одинаковом бюджете размер популяции влияет на число поколений, "
            "а вероятности мутации и скрещивания — на частоту изменения хромосом."
        )
        return "\n\n".join(notes + [explanation + " С пятью seed на точку оценки чувствительны к выборке."])

    def convergence_comment(self, by_fe: bool) -> str:
        grid = np.arange(1, self.design.final_budget + 1)
        curves = [self.fe_arrays(method, grid) if by_fe else self.step_arrays(method, "gbest")
                  for method in self.final]
        medians = np.array([np.median(curve, axis=0) for curve in curves])
        means = ", ".join(f"{METHOD_LABELS[name]} {curve[0]:g} → {curve[-1]:g}"
                          for name, curve in zip(self.final, medians))
        axis = "от первого FE до конца бюджета" if by_fe else "от шага 1 до последнего"
        equality = np.all(medians == medians[0], axis=0).sum()
        rationale = (
            "Общая сетка использует только уже наблюдавшиеся улучшения. "
            "При сильном наложении доля достижений порога различает отдельные запуски." if by_fe else
            "В первую колонию и начальную популяцию входит по 40 оценок. "
            "Поэтому график по шагам может скрыть различия внутри этой группы."
        )
        return f"Медианы {axis}: {means}. Все четыре медианы совпали в {equality} из {medians.shape[1]} точек. {rationale}"

    def thresholds_comment(self) -> str:
        texts = []
        for method in self.final:
            hits_29 = self.first_hits(method, 29)
            hits_28 = self.first_hits(method, 28)
            texts.append(f"{METHOD_LABELS[method]}: {(hits_29 == 1).sum()}/{len(hits_29)} при FE=1 "
                         f"для B≤29, {np.isfinite(hits_28).sum()}/{len(hits_28)} к концу для B≤28")
        return "; ".join(texts) + ". Порог B≤29 отражает скорость получения уровня жадных решений."

    def distribution_comment(self) -> str:
        descriptions = []
        for method, rows in self.final.items():
            counts = pd.Series([row["B"] for row in rows]).value_counts().sort_index()
            frequencies = ", ".join(f"B={stock_count} в {count} из {len(rows)}" for stock_count, count in counts.items())
            descriptions.append(f"{METHOD_LABELS[method]} — {frequencies}")
        return "; ".join(descriptions) + ". Частоты показывают устойчивость результата на выбранных seed этого экземпляра."

    def times_comment(self) -> str:
        ratios = []
        for family, (base, modified) in PAIRS.items():
            times = self.totals.set_index("method")["seconds"]
            ratios.append(f"{family} — {times[modified].median() / times[base].median():.2f}")
        seconds = sum(row["result"]["seconds"] for row in self.records)
        return (
            f"Отношение медиан времени «модификация / база»: {', '.join(ratios)}. "
            f"Суммарно поиск обеих серий занял {seconds / 60:.2f} мин. "
            "Просмотр рассчитывает дополнительный остаток при каждом выборе ACO. "
            "Расход на отдельные операции GA в основных замерах не выделялся."
        )

    def plan_comment(self) -> str:
        loads = validate_plan(self.instance, self.best_plan)
        count = sum(map(len, self.best_plan))
        waste = len(loads) * self.instance.stock_length - sum(loads)
        return (
            f"План заново проверен: {count} деталей, суммарная длина {sum(loads)}, "
            f"отход {waste}, максимальная загрузка {max(loads)}. "
            "Для показа среди всех допустимых записей использован минимум пары (B, D)."
        )

    def conclusions(self) -> str:
        parts = []
        for family, (base, modified) in PAIRS.items():
            comparison = self.pair_table(family).iloc[0]
            if comparison["Ничьи"] == comparison["Пар seed"]:
                quality = f"итоговые B совпали во всех {comparison['Ничьи']} парных запусках, разброс B одинаков"
            else:
                quality = (
                    f"{comparison['Выигрыши']} выигрышей и {comparison['Проигрыши']} проигрышей, "
                    f"средняя разность B = {comparison['Среднее ΔB']:+.3f}"
                )
            times = [np.median([row["seconds"] for row in self.final[method]]) for method in (base, modified)]
            hits = [int((self.first_hits(method, 29) == 1).sum()) for method in (base, modified)]
            parts.append(
                f"- **{family}.** По критерию основной гипотезы {quality}. Порог B≤29 на первом FE "
                f"взяли {hits[0]} базовых и {hits[1]} модифицированных запусков. "
                f"Медианное время составило {times[0]:.3f} и {times[1]:.3f} с соответственно."
            )
        final_optima = int((self.totals["B"] == self.optimum).sum())
        return "\n".join(parts) + (
            f"\n\nВ финальной серии {final_optima} из {len(self.totals)} запусков достигли оптимального B."
        )


def vars_for_parameter(method: str, parameter: str, value: float) -> dict:
    """Оставить базовые параметры и подставить единственное изменение."""
    config = asdict(DEFAULT_CONFIGS[method])
    config[parameter] = value
    return config
