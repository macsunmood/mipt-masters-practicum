"""Обучение, проверка на истории и прогноз для 47 инициатив."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "result"
FIELDS = ["lead", "stream", "teams", "systems"]
PARAMS = {
    "depth": 4,
    "learning_rate": 0.055,
    "l2_leaf_reg": 4,
    "random_seed": 42,
    "thread_count": 1,
    "verbose": False,
    "allow_writing_files": False,
}
TARGETS = ["hours", "days", "size"]
SIZES = ["XS", "S", "M", "L", "XL", "Extreme L"]
LIMITS = [16, 40, 80, 160, 320]
# Порог для пилота выбрали после сравнения на двух исторических периодах.
RISK_THRESHOLD = 0.065


def read_data(book):
    names = {
        "Key": "key",
        "выборка для финала": "final",
        "Размер итоговый": "size",
        "Размер (заявленный на старте)": "plan",
        "Трудозатраты (в часах)": "hours",
        "Lead time": "days",
        "Команда исполнитель": "teams",
        "Лидирующая команда": "lead",
        "Дата взятия в работу": "start",
        "Дата выкладки": "release",
        "Information System": "systems",
        "Stream инициатор": "stream",
    }
    df = book.parse(0, usecols=list(names)).rename(columns=names)
    df[FIELDS] = df[FIELDS].fillna("").apply(lambda s: s.str.strip())
    flags = df.final.fillna("").str.strip().str.lower()
    final = flags.eq("да")
    assert flags.isin(["", "да"]).all() and final.sum() == 47
    assert df.key.notna().all() and df.key.is_unique
    control = df.loc[final, ["key"] + FIELDS]
    hist = df.loc[~final].copy()
    hist["size"] = hist["size"].replace("extreme L", "Extreme L")
    # Английские месяцы в выгрузке. Разбираем независимо от языка Windows.
    months = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    for col in ["start", "release"]:
        for i, month in enumerate(months, 1):
            hist[col] = hist[col].str.replace(month, str(i), regex=False)
        hist[col] = pd.to_datetime(hist[col], format="%d/%m/%y %H:%M")
    assert (hist.release >= hist.start).all() and hist.days.ge(0).all()
    assert hist["size"].isin(SIZES).all() and hist.hours.dropna().ge(0).all()
    print(
        "Пропуски часов:",
        hist.hours.isna().sum(),
        "Нулевые часы:",
        hist.hours.eq(0).sum(),
    )
    # Нулевые списания могут означать пропуск. Выкладка в день старта допустима.
    hist["hours"] = hist.hours.where(hist.hours > 0)
    return hist, control


def items(text):
    return sorted({v.strip() for v in re.split(r"[,;\n]", text) if v.strip()})


def features(df):
    """Четыре поля карточки превращаем в индикаторы и два счётчика."""
    rows = []
    for r in df[FIELDS].itertuples(index=False):
        x = {"lead_" + (r.lead or "?"): 1, "stream_" + (r.stream or "?"): 1}
        for field in ["teams", "systems"]:
            names = items(getattr(r, field))
            x["n_" + field] = len(names)
            for name in names:
                x[field + "=" + name] = 1
        rows.append(x)
    return pd.DataFrame(rows, index=df.index).fillna(0).sort_index(axis=1)


def fit_risk(x, df):
    y = df["size"].eq("Extreme L").astype(int)
    return CatBoostClassifier(iterations=130, **PARAMS).fit(x, y)


def fit_models(df, regression_x, size_x, risk_x):
    """Общие настройки для MVP и сравнения наборов в ноутбуке."""
    models = {}
    for col, trees in [("hours", 30), ("days", 80)]:
        y = df[col].dropna()
        models[col] = CatBoostRegressor(iterations=trees, **PARAMS).fit(
            regression_x.loc[y.index], np.log1p(y)
        )
    models["size"] = CatBoostClassifier(iterations=130, **PARAMS).fit(
        size_x, df["size"]
    )
    models["risk"] = fit_risk(risk_x, df)
    return models


def fit(df):
    x = features(df)
    # F7 для часов и дней, F3 для размера, F5 для риска Extreme L.
    regression_x = x.loc[:, ~x.columns.str.startswith("stream_")]
    size_x = x.loc[:, x.columns.str.startswith(("lead_", "stream_", "teams="))]
    return fit_models(df, regression_x, size_x, x)


def predict_matrix(models, x):
    def inputs(name):
        # У каждой модели свой словарь, выученный только на доступной истории.
        return x.reindex(columns=models[name].feature_names_, fill_value=0)

    pred = pd.DataFrame(index=x.index)
    for col in ["hours", "days"]:
        log_y = models[col].predict(inputs(col), thread_count=2)
        pred[col] = np.expm1(log_y).clip(min=0)
    pred["size"] = models["size"].predict(inputs("size"), thread_count=2).ravel()
    pred["risk"] = models["risk"].predict_proba(inputs("risk"), thread_count=1)[:, 1]
    return pred


def predict(models, df):
    return predict_matrix(models, features(df))


def scores(test, pred):
    return pd.Series(
        {
            "MAE, ч": (test.hours - pred.hours).abs().mean(),
            "MAE, дни": (test.days - pred.days).abs().mean(),
            "Точный размер, %": 100 * (test["size"] == pred["size"]).mean(),
        }
    )


def estimate_ranges(pred, factors):
    """Переносим относительные ошибки из первого периода на текущую оценку."""
    return {
        label: np.maximum((pred[field] + 1) * ratio - 1, 0)
        for label, (field, ratio) in factors.items()
    }


def evaluate(hist, left, right, threshold, factors=None):
    train = hist[hist.release < left]
    test = hist[(hist.start >= left) & (hist.start < right)]
    print(f"Старты с {left} до {right}, правая граница не включена")
    assert (
        train.release.max() < test.start.min()
        and train.index.intersection(test.index).empty
    )
    print(
        f"Обучение: {len(train)}, с часами: {train.hours.count()}. "
        f"Проверка: {len(test)}, с часами: {test.hours.count()}.",
        flush=True,
    )

    rules = {"hours": "median", "days": "median", "size": lambda s: s.mode().iloc[0]}
    base = pd.DataFrame(index=test.index)
    for col in rules:
        base[col] = train[col].mode().iloc[0] if col == "size" else train[col].median()
    team = (
        test[["lead"]]
        .join(train.groupby("lead").agg(rules), on="lead")[TARGETS]
        .fillna(base)
    )
    models = fit(train)
    pred = predict(models, test)
    result = scores(test, pred)
    print(
        pd.DataFrame(
            {
                "Общее правило": scores(test, base),
                "По команде": scores(test, team),
                "CatBoost": result,
            }
        ).T.round(2),
        flush=True,
    )
    print(
        pd.crosstab(test["size"], pred["size"], rownames=["Факт"], colnames=["Прогноз"])
    )
    actual = test["size"].eq("Extreme L")
    flags = pred.risk >= threshold
    stats = {
        "n": len(test),
        "known": int(test.hours.count()),
        "hours": float(result.iloc[0]),
        "days": float(result.iloc[1]),
        "hits": int(test["size"].eq(pred["size"]).sum()),
        "extreme": int(actual.sum()),
        "found": int((actual & flags).sum()),
        "flags": int(flags.sum()),
    }
    print("Качество и предупреждения", stats)
    stats["baseline"] = scores(test, base).tolist()
    stats["team"] = scores(test, team).tolist()

    if factors is not None:
        # Проверяем границы без подбора по результатам второго периода.
        limits = estimate_ranges(pred, factors)
        for field in ("hours", "days"):
            actuals = test[field].dropna()
            lo, hi = limits[field + "_lo"], limits[field + "_hi"]
            covered = actuals.between(lo.loc[actuals.index], hi.loc[actuals.index])
            stats["covered_" + field] = int(covered.sum())
        # В срок P90 укладываются и те, кто закончил раньше нижней границы.
        stats["within_p90"] = int((test.days <= limits["days_hi"]).sum())
        print(f"В свой P90 уложились {stats['within_p90']} из {stats['n']} инициатив.")
        return stats

    # Для границ известны только исходы, доступные к началу второго периода.
    finished = test[test.release < right]
    stats["calibration_n"] = len(finished)
    stats["calibration_hours"] = int(finished.hours.count())
    factors = {}
    for field in ("hours", "days"):
        ratios = (finished[field] + 1) / (pred.loc[finished.index, field] + 1)
        for suffix, q in [("_lo", 0.1), ("_hi", 0.9)]:
            factors[field + suffix] = (field, float(ratios.quantile(q)))
    stats["factors"] = factors

    # По очереди перемешиваем исходные поля, каждый раз заново строим признаки.
    rng = np.random.default_rng(42)
    changes = {}
    for field in FIELDS:
        shuffled = test[FIELDS].copy()
        trials = []
        for _ in range(12):
            shuffled[field] = rng.permutation(test[field])
            trials.append(scores(test, predict(models, shuffled)))
        changes[field] = pd.DataFrame(trials).mean() - result
    print("Изменение метрик после перемешивания (точность в п.п.)")
    print(pd.DataFrame(changes).T.round(2))
    stats["importance"] = {field: delta.tolist() for field, delta in changes.items()}
    return stats


def acceptance(hist, sheet):
    # Второй лист. Excel хранит длительность UAT в сутках, в том числе долях суток.
    headers = sheet.row_values(0)
    detail = pd.DataFrame(
        {
            name: sheet.col_values(headers.index(field), 1)
            for name, field in [
                ("key", "Key"),
                ("type", "issuetype"),
                ("uat", "Time in UAT"),
            ]
        }
    )
    tasks = detail[detail.type == "Initiative"].drop_duplicates("key", keep=False)
    sample = hist[hist.plan == "S"].merge(tasks, on="key")
    sample["от минуты"] = sample.uat.where(sample.uat >= 1 / 1440)
    sample["короткая"] = sample.uat < 1 / 1440
    groups = sample.groupby("stream").agg(
        работ=("uat", "count"),
        дней=("uat", "median"),
        короче_минуты=("короткая", "sum"),
        без_коротких=("от минуты", "median"),
    )
    print(
        "План S. Медиана приёмки, дней. Последний столбец исключает записи короче минуты."
    )
    print(groups[groups.работ >= 10].round(2))


def export(hist, control, threshold, checks):
    OUT.mkdir(exist_ok=True)
    models = fit(hist)
    for name, model in models.items():
        model.save_model(str(OUT / f"{name}.cbm"))
    options = {c: sorted(set(hist[c]) - {""}) for c in ["lead", "stream"]}
    for c in ["teams", "systems"]:
        options[c] = sorted({item for text in hist[c] for item in items(text)})
    options.update(threshold=threshold, checks=checks)
    (OUT / "options.json").write_text(
        json.dumps(options, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pred = predict(models, control)
    assert pred.risk.between(0, 1).all()
    # Заказчику оставляем исходные четыре колонки. Сигнал для лида идёт отдельно.
    table = control[["key"]].join(pred[TARGETS].round(2))
    assert table.notna().all().all() and table.key.equals(control.key)
    assert (
        table["size"].isin(SIZES).all() and table[["hours", "days"]].ge(0).all().all()
    )
    table.columns = ["Key", "Трудозатраты (в часах)", "Lead time", "Размер итоговый"]
    with pd.ExcelWriter(OUT / "predictions.xlsx", engine="xlsxwriter") as writer:
        table.to_excel(writer, sheet_name="Прогноз", index=False, freeze_panes=(1, 1))
        writer.sheets["Прогноз"].set_column(0, 3, 26)
    review = pd.DataFrame(
        {
            "Key": control.key,
            "risk_score": pred.risk,
            "review": (pred.risk >= threshold).astype(int),
        }
    )
    review.to_csv(OUT / "extreme_review.csv", index=False, encoding="utf-8-sig")
    print("На дополнительную проверку:", review.review.sum(), "из", len(review))
    several = control.systems.map(items).str.len().gt(1)
    print("Контрольные заявки с несколькими системами и число предупреждений")
    print(
        review.groupby(several.rename("Несколько систем")).review.agg(["count", "sum"])
    )


if __name__ == "__main__":
    books = list(ROOT.glob("Хакатон_инициативы*.xls"))
    if len(books) != 1:
        raise SystemExit(
            "Положите рядом с train.py одну исходную книгу Хакатон_инициативы.xls."
        )
    with pd.ExcelFile(books[0], engine="xlrd") as book:
        history, control = read_data(book)
        print("История:", len(history), "Контроль:", len(control))
        print("Пустые поля в истории:", history[FIELDS].eq("").sum().to_dict())
        print(history[["hours", "days"]].describe(percentiles=[0.5, 0.9]).round(2))
        large = history["size"].eq("Extreme L")
        print(
            "Extreme L:",
            large.sum(),
            "работ,",
            history.hours[large].sum(),
            "ч из",
            history.hours.sum(),
        )
        print("Из них менее 320 часов:", history.hours[large].lt(320).sum())
        hours = history.hours.dropna()
        bands = np.array(SIZES)[np.searchsorted(LIMITS, hours, side="right")]
        print(
            "Расхождения размера со шкалой часов:",
            (history.loc[hours.index, "size"] != bands).sum(),
            "из",
            len(hours),
        )
        print(f"Порог предупреждения Extreme L для пилота: {RISK_THRESHOLD:.3f}")
        first = evaluate(history, "2025-10-01", "2026-04-01", RISK_THRESHOLD)
        second = evaluate(
            history, "2026-04-01", "2026-07-01", RISK_THRESHOLD, first["factors"]
        )
        checks = [first, second]
        acceptance(history, book.book.sheet_by_name("детализация"))
    print("Обучение на всей истории и расчёт прогноза для финала…", flush=True)
    export(history, control, RISK_THRESHOLD, checks)
    print("Готово. Прогнозы в result/predictions.xlsx")
