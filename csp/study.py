"""Протокол этапа 3, последовательный запуск и экспорт данных."""

import argparse
import csv
import json
import platform
from collections import Counter
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from .experiments import (
    BENCHMARK_PATH, DEFAULT_CONFIGS, RunSpec, load_pilot, read_run, run_id, run_trial, series_specs,
)
from .problem import Instance, read_instance, verify_waescher_test0005

PARAMETERS = {
    "aco": {"colony_size": (20, 40, 80), "beta": (1, 2, 4), "rho": (0.1, 0.2, 0.5)},
    "ga": {"population_size": (20, 40, 80), "p_mut": (0.05, 0.15, 0.30), "p_cross": (0.7, 0.9, 1.0)},
}


@dataclass(frozen=True, slots=True)
class StudyDesign:
    final_seeds: tuple[int, ...]
    final_budget: int
    sensitivity_seeds: tuple[int, ...]
    sensitivity_budget: int


DESIGNS = {
    "full": StudyDesign(tuple(range(1001, 1021)), 2400, tuple(range(101, 106)), 800),
    "quick": StudyDesign((1001,), 80, (101,), 80),
}


def study_specs(design: StudyDesign) -> list[RunSpec]:
    """В каждом блоке смещать первый метод на одну позицию."""
    methods = list(DEFAULT_CONFIGS)
    variations = {}
    for method, config in DEFAULT_CONFIGS.items():
        family = method.split("_", maxsplit=1)[0]
        variants = [config]
        for parameter, values in PARAMETERS[family].items():
            variants.extend(replace(config, **{parameter: value}) for value in values
                            if value != getattr(config, parameter))
        variations[method] = variants

    specs = []
    for seed_index, seed in enumerate(design.sensitivity_seeds):
        for variant in range(len(variations[methods[0]])):
            offset = (seed_index + variant) % len(methods)
            for method in methods[offset:] + methods[:offset]:
                specs.append(RunSpec("sensitivity", method, variations[method][variant], seed, design.sensitivity_budget))
    return specs + series_specs("final", design.final_seeds, design.final_budget, group_size=40)


def load_study(instance: Instance, directory: Path, design: StudyDesign) -> list[dict]:
    """Загрузить все запланированные записи, сверить их уникальность и объём."""
    verify_waescher_test0005(instance)
    specs = study_specs(design)
    records = [read_run(instance, spec, directory) for spec in specs]
    identifiers = {run_id(record["manifest"]) for record in records}
    if len(records) != len(identifiers):
        raise ValueError("Обнаружены повторные идентификаторы запусков.")

    groups = Counter(
        (row["manifest"]["series"], row["manifest"]["method"], tuple(sorted(row["manifest"]["config"].items())))
        for row in records
    )
    for (series, _, _), count in groups.items():
        seeds = design.final_seeds if series == "final" else design.sensitivity_seeds
        if count != len(seeds):
            raise ValueError(f"Неверное число наблюдений в серии {series}: {count}.")
    return records


def _write_file(path: Path, writer, *, encoding: str = "utf-8") -> None:
    temp = NamedTemporaryFile(mode="w", encoding=encoding, newline="", dir=path.parent, delete=False)
    staged = Path(temp.name)
    try:
        with temp:
            writer(temp)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _save_json(path: Path, data: dict) -> None:
    _write_file(path, lambda stream: json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False))


def _save_csv(path: Path, rows: list[dict]) -> None:
    def write(stream) -> None:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    _write_file(path, write, encoding="utf-8-sig")


def export_study(records: list[dict], directory: Path) -> None:
    """Собрать отдельные таблицы и архив планов из проверенных JSON."""
    runs, steps, improvements = [], [], []
    plans, parameters = {}, {}
    for row in records:
        manifest, result = row["manifest"], row["result"]
        identity = run_id(manifest)
        runs.append({
            "run_id": identity,
            "series": manifest["series"],
            "method": manifest["method"],
            "seed": manifest["seed"],
            "B": result["B"],
            "D": result["D"],
            "fe": result["fe"],
            "seconds": result["seconds"],
        })
        steps.extend({"run_id": identity} | event for event in result["history"])
        improvements.extend({"run_id": identity} | event for event in result["improvements"])
        plans[identity] = result["best_plan"]
        parameters[identity] = manifest
    for name, rows in (("runs", runs), ("steps", steps), ("improvements", improvements)):
        _save_csv(directory / f"{name}.csv", rows)
    _save_json(directory / "plans.json", plans)
    _save_json(directory / "parameters.json", parameters)


def _environment() -> dict:
    return {
        "os": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in ("numpy", "pandas", "matplotlib", "ipykernel", "nbconvert", "pytest")},
    }


def _forecast(instance: Instance, pilot_directory: Path, specs: list[RunSpec]) -> float | None:
    try:
        pilot = load_pilot(instance, pilot_directory)
    except (FileNotFoundError, ValueError):
        return None
    seconds = Counter()
    evaluations = Counter()
    for row in pilot:
        method = row["manifest"]["method"]
        seconds[method] += row["result"]["seconds"]
        evaluations[method] += row["result"]["fe"]
    return sum(spec.max_evals * seconds[spec.method] / evaluations[spec.method] for spec in specs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Выполнить или проверить протокол этапа 3.")
    parser.add_argument("mode", choices=DESIGNS)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--instance", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--verify-only", action="store_true", help="Проверить данные и заново построить выгрузки CSV/JSON.")
    args = parser.parse_args()

    instance = read_instance(args.instance)
    verify_waescher_test0005(instance)
    design = DESIGNS[args.mode]
    directory = args.output / args.mode
    specs = study_specs(design)
    counts = Counter(spec.series for spec in specs)
    print(f"{args.mode}: {counts['sensitivity']} прогонов чувствительности, {counts['final']} финальных, "
          f"{sum(spec.max_evals for spec in specs)} FE.", flush=True)

    if not args.verify_only:
        estimate = _forecast(instance, Path("results"), specs)
        if estimate is not None:
            print(f"Прогноз по пилоту для всей серии: {estimate:.1f} с ({estimate / 60:.2f} мин).", flush=True)
        else:
            print("Для прогноза времени нужен сохранённый пилот.", flush=True)
        directory.mkdir(parents=True, exist_ok=True)
        environment_path = directory / "environment.json"
        environment = _environment()
        if not environment_path.exists():
            _save_json(environment_path, environment)
        elif json.loads(environment_path.read_text(encoding="utf-8")) != environment:
            parser.error("Среда отличается от среды начатой серии. Для нового замера задайте отдельный --output.")
        for index, spec in enumerate(specs, start=1):
            row, resumed = run_trial(instance, spec, directory)
            result = row["result"]
            action = "проверен" if resumed else "выполнен"
            print(f"[{index}/{len(specs)}] {spec.series:11} {spec.method:14} seed={spec.seed} "
                  f"B={result['B']} D={result['D']:4} FE={result['fe']} {result['seconds']:.3f} с · {action}",
                  flush=True)
    records = load_study(instance, directory, design)
    export_study(records, directory)
    print(f"Проверено {len(records)} запусков и записаны сводные файлы в {directory}.", flush=True)


if __name__ == "__main__":
    main()
