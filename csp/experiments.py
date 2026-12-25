"""Запуск воспроизводимых серий и проверка сохранённых результатов."""

import argparse
import json
import platform
import re
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .aco import ACOConfig, solve_aco
from .ga import GAConfig, solve_ga
from .packing import validate_plan
from .problem import Instance, read_instance
from .search import Improvement, SearchResult, Step, score_loads

BENCHMARK_PATH = Path("benchmarks/Waescher_TEST0005.txt")
PILOT_SEEDS = (11, 12)
PILOT_BUDGET = 400
PILOT_GROUP_SIZE = 40
DEFAULT_CONFIGS = {
    "aco": ACOConfig(),
    "aco_lookahead": ACOConfig(lookahead=2.0),
    "ga": GAConfig(),
    "ga_group": GAConfig(crossover="group"),
}
METHOD_LABELS = {
    "aco": "ACO",
    "aco_lookahead": "ACO с просмотром",
    "ga": "GA с OX",
    "ga_group": "GA с наследованием группы",
}


def implementation_version() -> str:
    """Привязать повторное использование результатов к версии вычислительного кода."""
    digest = sha256()
    for name in ("aco.py", "ga.py", "search.py", "packing.py", "problem.py"):
        source = Path(__file__).with_name(name).read_text(encoding="utf-8")
        digest.update(source.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class RunSpec:
    series: str
    method: str
    config: ACOConfig | GAConfig
    seed: int
    max_evals: int

    @property
    def group_size(self) -> int:
        if isinstance(self.config, ACOConfig):
            return self.config.colony_size
        return self.config.population_size

    def manifest(self, instance: Instance) -> dict:
        return asdict(self) | {"instance_sha256": instance.fingerprint, "implementation": implementation_version()}


def series_specs(series: str, seeds: tuple[int, ...], max_evals: int, group_size: int) -> list[RunSpec]:
    """Чередовать порядок методов между seed одним и тем же способом."""
    methods = list(DEFAULT_CONFIGS)
    specs = []
    for index, seed in enumerate(seeds):
        offset = index % len(methods)
        for method in methods[offset:] + methods[:offset]:
            config = DEFAULT_CONFIGS[method]
            if isinstance(config, ACOConfig):
                config = replace(config, colony_size=group_size)
            else:
                config = replace(config, population_size=group_size)
            specs.append(RunSpec(series, method, config, seed, max_evals))
    return specs


def run_id(manifest: dict) -> str:
    """Вернуть идентификатор конфигурации запуска."""
    identity = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
    suffix = sha256(identity).hexdigest()[:24]
    return f"{manifest['method']}-{manifest['seed']}-{suffix}"


def _run_path(output: Path, manifest: dict) -> Path:
    return output / manifest["series"] / f"{run_id(manifest)}.json"


def verify_result(instance: Instance, spec: RunSpec, result: SearchResult) -> None:
    """Проверить план, бюджет, границы шагов и согласованность двух историй."""
    loads = validate_plan(instance, result.best_plan)
    if score_loads(instance.stock_length, loads) != (result.B, result.D):
        raise ValueError("План и итоговая оценка расходятся.")
    if result.fe != spec.max_evals or not isfinite(result.seconds) or result.seconds < 0:
        raise ValueError("Неверный бюджет или время запуска.")
    improvements = result.improvements
    if not improvements or improvements[0].fe != 1:
        raise ValueError("История улучшений должна начинаться с первого FE.")
    previous_fe = 0
    previous_score = (instance.part_count + 1, 0)
    for entry in improvements:
        score = (entry.B, entry.D)
        if not previous_fe < entry.fe <= result.fe or not (
            instance.lower_bound <= entry.B <= instance.part_count and 0 <= entry.D and score < previous_score
        ):
            raise ValueError("Неверный FE или порядок улучшений.")
        previous_fe, previous_score = entry.fe, score
    if previous_score != (result.B, result.D):
        raise ValueError("Последнее улучшение расходится с итогом.")

    fe = 0
    improvement_index = 0
    seconds = 0.0
    for number, step in enumerate(result.history, start=1):
        size = min(spec.group_size, result.fe - fe)
        fe += size
        while improvement_index + 1 < len(improvements) and improvements[improvement_index + 1].fe <= fe:
            improvement_index += 1
        best = improvements[improvement_index]
        if (
            size < 1 or (step.step, step.fe, step.candidates) != (number, fe, size)
            or step.partial != (size < spec.group_size) or (step.gbest, step.D) != (best.B, best.D)
            or not step.gbest <= step.mean_B <= instance.part_count
            or not seconds <= step.seconds <= result.seconds
        ):
            raise ValueError(f"Несогласованная запись шага {number}.")
        if isinstance(spec.config, GAConfig):
            if step.diversity is None or not 1 / size <= step.diversity <= 1:
                raise ValueError(f"Неверное разнообразие GA на шаге {number}.")
        elif step.diversity is not None:
            raise ValueError("Разнообразие популяции применяется только к GA.")
        seconds = step.seconds
    if fe != result.fe:
        raise ValueError("История шагов не покрывает весь бюджет.")


def read_run(instance: Instance, spec: RunSpec, output: Path) -> dict:
    """Загрузить и проверить сохранённый запуск с совпадающей конфигурацией."""
    manifest = spec.manifest(instance)
    path = _run_path(output, manifest)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["manifest"] != manifest:
        raise ValueError("Параметры сохранённого запуска расходятся с ожидаемыми.")
    fields = payload["result"]
    result = SearchResult(**(fields | {
        "improvements": tuple(Improvement(**row) for row in fields["improvements"]),
        "history": tuple(Step(**row) for row in fields["history"]),
    }))
    verify_result(instance, spec, result)
    return payload


def run_trial(instance: Instance, spec: RunSpec, output: Path) -> tuple[dict, bool]:
    """Вернуть сохранённый проверенный запуск или выполнить и сохранить новый."""
    manifest = spec.manifest(instance)
    path = _run_path(output, manifest)
    if path.exists():
        try:
            return read_run(instance, spec, output), True
        except (ValueError, TypeError, KeyError) as error:
            print(f"Пересчёт {path.name}: {error}")

    if isinstance(spec.config, ACOConfig):
        result = solve_aco(instance, spec.config, spec.seed, spec.max_evals)
    else:
        result = solve_ga(instance, spec.config, spec.seed, spec.max_evals)
    verify_result(instance, spec, result)
    fields = asdict(result)
    fields["improvements"] = list(fields["improvements"])
    fields["history"] = list(fields["history"])
    payload = {
        "manifest": manifest,
        "environment": {
            "os": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "result": fields,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staged_path = Path(staging.name)
    try:
        with staging:
            json.dump(payload, staging, ensure_ascii=False, indent=2, allow_nan=False)
            staging.write("\n")
        staged_path.replace(path)
    finally:
        staged_path.unlink(missing_ok=True)
    return payload, False


def load_pilot(instance: Instance, output: Path) -> list[dict]:
    """Загрузить все восемь проверенных записей стандартного пилота."""
    specs = series_specs("pilot", PILOT_SEEDS, PILOT_BUDGET, PILOT_GROUP_SIZE)
    return [read_run(instance, spec, output) for spec in specs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Запустить четыре метода раскроя и сохранить серию.")
    parser.add_argument("--instance", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--series", default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=PILOT_SEEDS)
    parser.add_argument("--budget", type=int, default=PILOT_BUDGET)
    parser.add_argument("--group-size", type=int, default=PILOT_GROUP_SIZE)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.series):
        parser.error("Название серии может содержать буквы ASCII, цифры, дефис и подчёркивание.")
    if args.budget < 1 or args.group_size < 1 or min(args.seeds) < 0:
        parser.error("Бюджет и размер группы должны быть положительными, seed — неотрицательными.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Значения seed должны быть уникальными внутри серии.")

    instance = read_instance(args.instance)
    specs = series_specs(args.series, tuple(args.seeds), args.budget, args.group_size)
    print(f"Серия {args.series}: {len(specs)} запусков, до {len(specs) * args.budget} FE.")
    for spec in specs:
        payload, resumed = run_trial(instance, spec, args.output)
        result = payload["result"]
        source = "уже проверен" if resumed else "выполнен"
        print(
            f"{spec.method:14} seed={spec.seed:<4} B={result['B']} D={result['D']:<6} "
            f"FE={result['fe']:<4} {result['seconds']:.3f} с ({source})",
            flush=True,
        )


if __name__ == "__main__":
    main()
