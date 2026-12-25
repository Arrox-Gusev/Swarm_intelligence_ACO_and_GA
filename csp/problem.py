"""Входные данные и контрольные характеристики задачи раскроя."""

import re
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PartType:
    """Тип детали с номером из входного файла."""

    number: int
    length: int
    demand: int


@dataclass(frozen=True, slots=True)
class Instance:
    """Заготовка и типы в исходном порядке, с развёрнутым спросом."""

    stock_length: int
    types: tuple[PartType, ...]
    part_type_ids: tuple[int, ...] = field(init=False, repr=False)
    part_lengths: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.types:
            raise ValueError("Число типов m должно быть положительным.")
        if self.stock_length <= 0:
            raise ValueError("Длина заготовки L должна быть положительной.")
        for number, part in enumerate(self.types, start=1):
            if part.number != number:
                raise ValueError(f"Ожидался тип {number}, получен тип {part.number}.")
            if part.length <= 0 or part.demand <= 0:
                raise ValueError(f"Тип {number}: длина и спрос должны быть положительными.")
            if part.length > self.stock_length:
                raise ValueError(f"Тип {number}: длина {part.length} превышает L={self.stock_length}.")

        type_ids = tuple(part.number for part in self.types for _ in range(part.demand))
        lengths = tuple(self.types[number - 1].length for number in type_ids)
        object.__setattr__(self, "part_type_ids", type_ids)
        object.__setattr__(self, "part_lengths", lengths)

    @property
    def part_count(self) -> int:
        return len(self.part_lengths)

    @property
    def total_length(self) -> int:
        return sum(part.length * part.demand for part in self.types)

    @property
    def lower_bound(self) -> int:
        return (self.total_length + self.stock_length - 1) // self.stock_length

    @property
    def fingerprint(self) -> str:
        """SHA-256 исходных чисел в канонической десятичной записи."""
        values = [len(self.types), self.stock_length]
        for part in self.types:
            values.extend((part.length, part.demand))
        canonical = " ".join(map(str, values)).encode("ascii")
        return sha256(canonical).hexdigest()


def read_instance(path: str | Path) -> Instance:
    """Прочитать экземпляр BPPLIB CSP, разделяя поля по пробельным символам."""
    tokens = Path(path).read_text(encoding="utf-8-sig").split()
    if len(tokens) < 2:
        raise ValueError("Нужны первые два поля m и L.")

    values = []
    for number, token in enumerate(tokens, start=1):
        if re.fullmatch(r"[+-]?[0-9]+", token) is None:
            raise ValueError(f"Поле {number}: ожидалось целое число, получено {token!r}.")
        values.append(int(token))

    type_count, stock_length = values[:2]
    if type_count <= 0:
        raise ValueError("Число типов m должно быть положительным.")
    expected_count = 2 + 2 * type_count
    if len(values) != expected_count:
        raise ValueError(f"Ожидалось {expected_count} полей, найдено {len(values)}.")

    types = tuple(
        PartType(number, length, demand)
        for number, (length, demand) in enumerate(zip(values[2::2], values[3::2]), start=1)
    )
    return Instance(stock_length, types)


WAESCHER_TEST0005_OPTIMUM = 28
WAESCHER_TEST0005_SHA256 = "251a267205bbc2a8afcbc5042d0b0976ecfdf7f71f0372e8aaf3f37201efa601"


def verify_waescher_test0005(instance: Instance) -> None:
    """Явно сверить содержимое экземпляра с эталоном Waescher_TEST0005."""
    actual = (len(instance.types), instance.stock_length, instance.part_count, instance.total_length)
    expected = (57, 10000, 114, 279935)
    fingerprint = instance.fingerprint
    if actual != expected or fingerprint != WAESCHER_TEST0005_SHA256:
        raise ValueError(
            f"Waescher_TEST0005: (m, L, N, S) = {actual}, ожидалось {expected}. "
            f"SHA-256 = {fingerprint}, ожидалось {WAESCHER_TEST0005_SHA256}. "
            "Проверьте формат, порядок строк и источник файла."
        )
