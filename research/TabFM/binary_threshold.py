"""Сравнение порогов на сохранённых баллах Extreme L, Python 3.10+.

Из папки с results выполните python binary_threshold.py. Веса, исходный XLS и GPU не нужны.
Для отдельной заявки укажите балл модели, например python binary_threshold.py 0.12
Аргумент — балл бинарного TabFM с полной историей. Он не калиброван как вероятность.
"""

import csv
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
EARLY = ["2024Q4", "2025Q1", "2025Q2", "2025Q3"]
TEST = ["old", "next"]
TABFM_THRESHOLD = 0.1005
# Параметры исторического сравнения. Рабочий порог приложения задаётся в train.py.
VARIANTS = [
    ("cat_binary", "CatBoost, прежний порог", 0.04515080635263284),
    ("cat_binary", "CatBoost, промежуточный порог", 0.057),
    ("cat_binary", "CatBoost, пилот", 0.065),
    ("tab_binary", "TabFM, вся доступная история", TABFM_THRESHOLD),
    ("tab_near", "TabFM, ближайшие аналоги", 0.031),
    ("tab_adaptive", "TabFM, аналоги с квотами", 0.048),
]


def read(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def report(rows, model, cutoff):
    flags = [float(r[model]) >= cutoff for r in rows]
    labels = [int(r["y"]) for r in rows]
    tp = sum(y for y, flag in zip(labels, flags) if flag)
    fp = sum(flags) - tp
    recall = f"{tp / sum(labels):.2%}" if sum(labels) else "—"
    precision = f"{tp / sum(flags):.2%}" if sum(flags) else "—"
    print(
        f"  сигналов {sum(flags)}/{len(rows)}, найдено {tp}/{sum(labels)}, "
        f"ложных {fp}, полнота {recall}, точность сигналов {precision}"
    )


def main():
    early = [r for period in EARLY for r in read(period)]
    old, new = map(read, TEST)
    assert [len(early), len(old), len(new)] == [327, 188, 90]
    assert len({r["key"] for r in early + old + new}) == 605
    if len(sys.argv) > 1:
        score = float(sys.argv[1].replace(",", "."))
        if not 0 <= score <= 1:
            raise SystemExit("Нужен балл бинарного TabFM от 0 до 1.")
        limit = TABFM_THRESHOLD
        print(f"TabFM с полной историей. Балл {score:.6f}, порог {limit:.4f}")
        print(
            "Проверить риск Extreme L"
            if score >= limit
            else "Порог проверки не достигнут"
        )
        return
    print("Пороги сопоставлены после просмотра двух поздних периодов.")
    for model, name, limit in VARIANTS:
        print(f"\n{name}. Порог {limit:.6f}")
        print("Октябрь 2025 – март 2026")
        report(old, model, limit)
        print("Апрель – июнь 2026")
        report(new, model, limit)
        print("Оба периода с фиксированным порогом")
        report(old + new, model, limit)
        print("Для сопоставления — четыре более ранних квартала")
        report(early, model, limit)


if __name__ == "__main__":
    main()
