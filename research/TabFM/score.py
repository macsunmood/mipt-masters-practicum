"""Пересчитать результаты по сохранённым выходам. Достаточно Python, pandas и scikit-learn."""

import math
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PERIODS = ["2024Q4", "2025Q1", "2025Q2", "2025Q3", "old", "next"]
METHODS = [
    "cat_hours",
    "cat_six",
    "cat_binary",
    "tab_xl_plus",
    "tab_six",
    "tab_binary",
    "tab_near",
    "tab_adaptive",
    "mixed_rank",
    "two_lists",
]


def order(d, method):
    return d.sort_values([method, "key"], ascending=[False, True]).index.tolist()


def select(d, method, k):
    if method == "two_lists":
        # 70% мест бинарному CatBoost, оставшиеся места TabFM, пропуская дубли.
        cat = order(d, "cat_binary")[: round(0.7 * k)]
        tab = [x for x in order(d, "tab_binary") if x not in cat]
        return (cat + tab)[:k]
    return order(d, method)[:k]


def summary(d, period, fraction):
    p = int(d.y.sum())
    k = math.ceil(len(d) * fraction)
    yes = set(d.index[d.y == 1])
    ref = set(select(d, "cat_binary", k)) & yes
    rows = []
    for col in METHODS:
        selected = select(d, col, k)
        found = set(selected) & yes
        tp = len(found)
        ap = average_precision_score(d.y, d[col]) if col != "two_lists" else None
        rows.append(
            dict(
                period=period,
                method=col,
                budget=fraction,
                n=len(d),
                positives=p,
                reviews=k,
                found=tp,
                missed=p - tp,
                false_alarms=k - tp,
                precision=tp / k,
                recall=tp / p,
                AP=ap,
                extra_vs_cat=len(found - ref),
                lost_vs_cat=len(ref - found),
            )
        )
    return rows


def main():
    periods = {p: pd.read_csv(OUT / f"{p}.csv") for p in PERIODS}
    rows = []
    for name, d in periods.items():
        assert d.key.is_unique and d.y.isin([0, 1]).all() and d.fold.eq(name).all()
        for f in [0.1, 0.2, 0.3]:
            rows.extend(summary(d, name, f))
    assert pd.concat(periods.values()).key.is_unique
    stats = pd.DataFrame(rows)
    stats.to_csv(OUT / "summary.csv", index=False, float_format="%.8f")
    primary = stats[stats.budget == 0.2]
    print(primary.pivot(index="method", columns="period", values="found").to_string())
    for name in ["old", "next"]:
        print(
            primary[primary.period == name][
                [
                    "method",
                    "positives",
                    "reviews",
                    "found",
                    "precision",
                    "recall",
                    "AP",
                    "extra_vs_cat",
                    "lost_vs_cat",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )
    grouped = primary.groupby("method")[["found", "reviews", "positives"]].sum()
    grouped["recall"] = grouped.found / grouped.positives
    grouped["precision"] = grouped.found / grouped.reviews
    grouped.to_csv(OUT / "total_20.csv", float_format="%.6f")
    review = []
    for name, d in periods.items():
        k = math.ceil(len(d) * 0.2)
        a = d[["key", "fold", "y", "k", "near_E"]].copy()
        for field in ["cat_binary", "tab_binary", "tab_near", "tab_adaptive", "mixed_rank"]:
            ix = order(d, field)
            a.loc[ix, field + "_rank"] = range(1, len(a) + 1)
            a[field + "_rank"] = a[field + "_rank"].astype(int)
        a["budget"] = k
        review.append(a.sort_values("tab_near_rank"))
    pd.concat(review).to_csv(OUT / "review.csv", index=False)
    print(grouped.to_string())


if __name__ == "__main__":
    main()
