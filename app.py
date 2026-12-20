import json

import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier, CatBoostRegressor

from train import FIELDS, OUT, estimate_ranges, predict

LABELS = {
    "lead": "Ведущая команда",
    "stream": "Стрим-инициатор",
    "teams": "Команды-исполнители",
    "systems": "Затронутые системы",
}
EXAMPLES = {
    "Статус оплаты на сайте": ("E-com", "Маркетинг", ["E-com"], ["Сайт"]),
    "Обмен статусами оплаты": (
        "E-com",
        "Маркетинг",
        ["E-com"],
        ["Сайт", "Интеграционная шина"],
    ),
    "Отчёт по отгрузкам": (
        "WMS",
        "WMS",
        ["WMS PSI", "Data Platform"],
        ["WMS PSI", "BI"],
    ),
}
NEW = "Новая инициатива"


def number(value, digits=1, signed=False):
    if abs(value) < 0.5 * 10 ** (-digits):
        value = 0
    return format(value, f"{'+' if signed else ''}.{digits}f").replace(".", ",")


def percent(part, total):
    return f"{number(100 * part / total)} %" if total else "-"


@st.cache_resource(show_spinner="Загружаем модели…")
def load_models(version):
    models = {
        "hours": CatBoostRegressor(),
        "days": CatBoostRegressor(),
        "size": CatBoostClassifier(),
        "risk": CatBoostClassifier(),
    }
    for name, model in models.items():
        model.load_model(str(OUT / f"{name}.cbm"))
    return models


def prefill():
    example = st.session_state.sample
    st.session_state.title = example if example in EXAMPLES else ""
    values = EXAMPLES.get(example, (None, None, [], []))
    for k, v in zip(FIELDS, values):
        st.session_state[k] = list(v) if isinstance(v, list) else v


def inputs(catalog):
    if "sample" not in st.session_state:
        st.session_state.sample = next(iter(EXAMPLES))
        prefill()
    st.selectbox(
        "Заполнить по примеру", [*EXAMPLES, NEW], key="sample", on_change=prefill
    )
    st.text_input(
        "Название инициативы",
        key="title",
        placeholder="Необязательно",
        max_chars=500,
        help="Используется в выгрузке. На прогноз влияют четыре поля ниже.",
    )
    for key in FIELDS:
        if key in ("lead", "stream"):
            st.selectbox(
                LABELS[key],
                catalog[key],
                index=None,
                key=key,
                placeholder="Выберите из списка",
            )
        else:
            st.multiselect(
                LABELS[key],
                catalog[key],
                key=key,
                placeholder="Выберите один или несколько вариантов",
            )
    st.button(
        "Вернуть исходные значения",
        on_click=prefill,
        width="stretch",
        icon=":material/restart_alt:",
    )
    return {k: st.session_state[k] for k in FIELDS}


def as_row(card):
    return {
        key: ", ".join(val) if isinstance(val, list) else val
        for key, val in card.items()
    }


def show_result(r, options):
    large = r["size"] == "Extreme L"
    threshold = options["threshold"]
    flag = r["risk"] >= threshold
    st.html(f"""
        <div class="summary">
          <div><span>Трудозатраты</span><strong>{number(r["hours"])} <small>чел.-ч</small></strong>
            <span>Диапазон {number(r["hours_lo"])}-{number(r["hours_hi"])} ч</span></div>
          <div><span>{"Справочный" if large else "Календарный"} срок</span>
            <strong>{number(r["days"])} <small>дн.</small></strong>
            <span>Диапазон {number(r["days_lo"])}-{number(r["days_hi"])} дн.</span></div>
          <div><span>Размер инициативы</span><strong>{r["size"]}</strong></div>
        </div>""")

    status = "Нужна проверка" if flag else "Ниже порога"
    st.html(f"""
        <div class="risk {"alert" if flag else ""}">
          <div><b>Риск Extreme L</b><span>Балл {number(r["risk"], 6)} | порог {number(threshold, 3)}</span></div>
          <strong>{status}</strong>
        </div>""")
    if flag or large:
        st.warning(
            "Для Extreme L срок только справочный. Согласуйте объём и оцените этапы отдельно."
            if large
            else "Проверьте границы задачи и зависимости с командами. Сигнал не меняет прогноз размера."
        )
    if not large:
        st.markdown(
            f"Для планирования с запасом можно взять **{number(r['days_hi'])} дн.** "
            "Это верхняя граница диапазона срока (P90)."
        )
        st.caption(
            "Срок включает ожидание и приёмку. Фактический срок может оказаться больше."
        )


def show_accuracy(check):
    with st.expander("Насколько точен прогноз?"):
        n, known = check["n"], check["known"]
        st.write(
            f"На {n} инициативах, начатых в апреле - июне 2026 года, "
            f"средняя абсолютная ошибка составила **{number(check['hours'])} чел.-ч** "
            f"и **{number(check['days'])} дн.** Часы известны у {known} инициатив. "
            f"Размер модель угадала в {check['hits']} случаях из {n}."
        )
        st.write(
            f"В диапазоны попали **{percent(check['covered_hours'], known)}** "
            f"значений трудозатрат и **{percent(check['covered_days'], n)}** сроков. "
            "Цель для обоих диапазонов — 80 %."
        )
        within = check["within_p90"]
        st.write(
            f"В свой срок P90 уложились **{within} из {n} инициатив "
            f"({percent(within, n)})**. Ещё {n - within} завершились позже."
        )


def explain(models, row, r):
    with st.expander("Как поля заявки влияют на прогноз"):
        st.write(
            "По очереди оставляем одно поле пустым и сравниваем прогноз с полной карточкой. "
            "Плюс означает, что заполнение поля повысило оценку. Разницы нельзя складывать."
        )
        reduced = pd.DataFrame([{**row, key: ""} for key in FIELDS])
        alt = predict(models, reduced)
        st.table(
            pd.DataFrame(
                {
                    "Поле": [LABELS[k] for k in FIELDS],
                    "Изменение, ч": [
                        number(r["hours"] - x, signed=True) for x in alt.hours
                    ],
                    "Изменение, дн.": [
                        number(r["days"] - x, signed=True) for x in alt.days
                    ],
                }
            ).set_index("Поле")
        )
        st.caption(
            "Для часов и дней используются ведущая команда, исполнители, системы и длины списков. Стрим участвует в прогнозе размера и риска. Для неполных карточек расчёт условный."
        )


def estimate_csv(title, row, r, threshold):
    values = {
        "Инициатива": title,
        **{LABELS[k]: row[k] for k in FIELDS},
        "Трудозатраты, ч": r["hours"],
        "Календарный срок, дн.": r["days"],
        "Итоговый размер": r["size"],
        "Часы от": r["hours_lo"],
        "Часы до": r["hours_hi"],
        "Дни от": r["days_lo"],
        "Дни до (P90)": r["days_hi"],
        "Балл Extreme L": r["risk"],
        "Порог": threshold,
        "Нужна проверка": "Да" if r["risk"] >= threshold else "Нет",
        "Статус срока": "Справочно" if r["size"] == "Extreme L" else "Оценка",
    }
    for key, value in values.items():
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            values[key] = "'" + value
    return (
        pd.DataFrame([values])
        .to_csv(index=False, sep=";", decimal=",")
        .encode("utf-8-sig")
    )


def single_view(models, options):
    left, right = st.columns([1, 2], gap="large")
    with left, st.container(key="card", border=True):
        card = inputs(options)
    with right:
        missing = [LABELS[k].lower() for k, v in card.items() if not v]
        if missing:
            st.info(
                "Чтобы получить оценку, заполните поля «"
                + "», «".join(missing)
                + "». Название необязательно."
            )
            return
        row = as_row(card)
        r = predict(models, pd.DataFrame([row])).iloc[0].to_dict()
        r.update(estimate_ranges(r, options["checks"][0]["factors"]))
        show_result(r, options)
        show_accuracy(options["checks"][1])
        explain(models, row, r)
        st.download_button(
            "Скачать оценку CSV",
            estimate_csv(st.session_state.title, row, r, options["threshold"]),
            "estimate.csv",
            "text/csv",
            icon=":material/download:",
            type="primary",
            on_click="ignore",
        )


def main():
    st.set_page_config(page_title="Петрович-Тех | Оценка ИТ-инициатив", layout="wide")
    st.html("""
        <style>
        .stMainBlockContainer{max-width:1390px;padding-top:4.15rem;padding-bottom:2.5rem}
        .brand{font:750 .78rem/1.45 sans-serif;letter-spacing:.09em;border-left:7px solid #ffc32e;padding-left:.65rem}
        h1{font-size:clamp(1.75rem,3vw,2.4rem)!important;padding-top:0!important;padding-bottom:.2rem!important;letter-spacing:-.03em}
        .st-key-card{background:#f8fafc;border-color:#dbe4ef;border-radius:14px}
        .st-key-card [data-baseweb="select"]>div,.st-key-card [data-baseweb="base-input"]{background:#fff}
        .st-key-card [data-baseweb="select"]>div,.st-key-card [data-baseweb="input"]{border:1px solid #d5dfec}
        [data-baseweb="tag"]{max-width:98%;height:auto;min-height:1.75rem}
        [data-baseweb="tag"] span{max-width:100%;white-space:normal;overflow-wrap:anywhere}
        [data-testid="stCaptionContainer"] p{color:#516780}
        .summary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem}
        .summary>div{border:1px solid #dbe4ef;background:white;border-radius:13px;padding:1.05rem 1.15rem;display:flex;flex-direction:column;gap:.2rem}
        .summary span,.risk span{font-size:.875rem;line-height:1.45;color:#49627f}
        .summary span:first-child{font-size:.93rem;font-weight:600;color:#294462}
        .summary strong{font-size:clamp(1.6rem,2.5vw,2.15rem);line-height:1.45;color:#102e52;white-space:nowrap;letter-spacing:-.025em}
        .summary small{font-size:.56em;letter-spacing:0;font-weight:500}
        .summary div:last-child{background:#f1f6fc;border-color:#d5e4f6}
        .risk,.risk>div{display:flex;align-items:center;justify-content:space-between;gap:.6rem 1rem;flex-wrap:wrap}
        .risk{border:1px solid #dae4ed;border-radius:10px;padding:.85rem 1rem}
        .risk strong{color:#12654d;background:#e6f5ee;padding:.22rem .7rem;border-radius:50px;font-size:.88rem}
        .risk.alert{background:#fffbef;border-color:#ffdb8d}
        .risk.alert strong{color:#744200;background:#ffe5a7}
        @media(max-width:1050px){.summary>div{padding:.75rem}.summary{gap:.4rem}.summary small{font-size:.52em}}
        @media(max-width:900px){.summary>div{padding:.65rem}.summary span{font-size:.8rem}}
        @media(max-width:600px){
          .stMainBlockContainer{padding-left:1rem;padding-right:1rem}
          .summary{grid-template-columns:1fr 1fr}
          .summary>div:last-child{grid-column:span 2;display:flex;flex-direction:row;align-items:center;justify-content:space-between;gap:.5rem}
          .summary strong{font-size:1.35rem}
          .risk>div{gap:.3rem}
        }
        </style>
        <div class="brand">ПЕТРОВИЧ-ТЕХ</div>""")
    st.title("Оценка ИТ-инициатив")
    paths = [
        OUT / name
        for name in ("options.json", "hours.cbm", "days.cbm", "size.cbm", "risk.cbm")
    ]
    if not all(p.is_file() for p in paths):
        st.error(
            "Для запуска нужна папка result с четырьмя моделями и файлом options.json."
        )
        st.stop()
    options = json.loads(paths[0].read_text(encoding="utf-8"))
    checks = options.get("checks", [])
    if len(checks) != 2 or "factors" not in checks[0] or "within_p90" not in checks[1]:
        st.error(
            "Обновите result/options.json из комплекта проекта или запустите train.py с исходной книгой."
        )
        st.stop()
    models = load_models(tuple(p.stat().st_mtime_ns for p in paths))
    single_view(models, options)


if __name__ == "__main__":
    main()
