from pathlib import Path

import pytest

from csp.problem import PartType, read_instance, verify_waescher_test0005


def test_parser_preserves_type_order_and_expands_demand(tmp_path):
    path = tmp_path / "instance.txt"
    path.write_bytes(b"\xef\xbb\xbf 3\r\n\r\n10\r\n 4\t2 \r\n7 1\r\n4\t1\r\n")

    instance = read_instance(path)

    assert instance.stock_length == 10
    assert instance.types == (PartType(1, 4, 2), PartType(2, 7, 1), PartType(3, 4, 1))
    assert instance.part_type_ids == (1, 1, 2, 3)
    assert instance.part_lengths == (4, 4, 7, 4)
    assert (instance.part_count, instance.total_length, instance.lower_bound) == (4, 19, 2)
    equivalent = tmp_path / "equivalent.txt"
    equivalent.write_text("3 10 4 +002 7 1 4 1", encoding="ascii")
    assert instance.fingerprint == read_instance(equivalent).fingerprint


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "поля m и L"),
        ("1 10 3", "Ожидалось 4 полей, найдено 3"),
        ("1 10 3 2 7", "Ожидалось 4 полей, найдено 5"),
        ("1 10 3.5 2", "Поле 3: ожидалось целое число"),
        ("1 1_0 3 2", "Поле 2: ожидалось целое число"),
        ("0 10", "m должно быть положительным"),
        ("-1 10", "m должно быть положительным"),
        ("1 0 2 3", "L должна быть положительной"),
        ("1 10 -2 3", "Тип 1: длина и спрос должны быть положительными"),
        ("1 10 2 0", "Тип 1: длина и спрос должны быть положительными"),
        ("1 10 11 1", "Тип 1: длина 11 превышает L=10"),
    ],
)
def test_rejects_invalid_input(tmp_path, content, message):
    path = tmp_path / "invalid.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_instance(path)


def test_waescher_reference_and_order(tmp_path):
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "Waescher_TEST0005.txt"
    instance = read_instance(path)

    verify_waescher_test0005(instance)
    assert (len(instance.types), instance.stock_length, instance.part_count) == (57, 10000, 114)
    assert (instance.total_length, instance.lower_bound) == (279935, 28)
    assert instance.fingerprint == "251a267205bbc2a8afcbc5042d0b0976ecfdf7f71f0372e8aaf3f37201efa601"

    lines = path.read_text(encoding="utf-8-sig").splitlines()
    lines[2], lines[3] = lines[3], lines[2]
    reordered = tmp_path / path.name
    reordered.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_waescher_test0005(read_instance(reordered))
