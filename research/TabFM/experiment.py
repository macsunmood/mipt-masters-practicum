"""Extreme L. Бинарная задача и очередь на экспертную проверку."""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from tabfm_model import load_net, forward
from fetch import COMMIT, REVISION, WEIGHTS

LABELS = ["XS", "S", "M", "L", "XL", "Extreme L"]
FIELDS = ["lead", "stream", "teams", "systems"]
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PERIODS = {
    "old": ("2025-10-01", "2026-04-01"),
    "next": ("2026-04-01", "2026-07-01"),
    "2024Q4": ("2024-10-01", "2025-01-01"),
    "2025Q1": ("2025-01-01", "2025-04-01"),
    "2025Q2": ("2025-04-01", "2025-07-01"),
    "2025Q3": ("2025-07-01", "2025-10-01"),
}


def read_history(book):
    cols = {
        "Key": "key",
        "выборка для финала": "blind",
        "Размер итоговый": "size",
        "Трудозатраты (в часах)": "hours",
        "Дата взятия в работу": "start",
        "Дата выкладки": "release",
        "Команда исполнитель": "teams",
        "Information System": "systems",
        "Лидирующая команда": "lead",
        "Stream инициатор": "stream",
    }
    h = pd.read_excel(book, engine="xlrd", usecols=list(cols)).rename(columns=cols)
    flags = h.blind.fillna("").str.strip().str.lower()
    assert h.key.is_unique and flags.eq("да").sum() == 47 and flags.isin(["", "да"]).all()
    h = h[flags == ""].copy()
    h[FIELDS] = h[FIELDS].fillna("").apply(lambda v: v.str.strip())
    h["size"] = h["size"].replace("extreme L", "Extreme L")
    h["hours"] = h.hours.where(h.hours > 0)
    for field in ("start", "release"):
        for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1):
            h[field] = h[field].str.replace(m, str(i), regex=False)
        h[field] = pd.to_datetime(h[field], format="%d/%m/%y %H:%M")
    assert h["size"].isin(LABELS).all() and (h.release >= h.start).all()
    return h


def tags(text):
    return {s.strip() for s in re.split(r"[,;\n]", text) if s.strip()}


def features(d):
    rows = []
    for r in d[FIELDS].itertuples(index=False):
        a = {"lead_" + (r.lead or "?"): 1, "stream_" + (r.stream or "?"): 1}
        for f in ["teams", "systems"]:
            v = tags(getattr(r, f))
            a["n_" + f] = len(v)
            for name in v:
                a[f + "=" + name] = 1
        rows.append(a)
    return pd.DataFrame(rows, index=d.index).fillna(0).sort_index(axis=1)


def cat_scores(x, z, tr, result):
    opts = dict(
        depth=4,
        learning_rate=0.055,
        l2_leaf_reg=4,
        random_seed=42,
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )
    y = tr.hours.dropna()
    reg = CatBoostRegressor(iterations=30, **opts).fit(x.loc[y.index], np.log1p(y))
    result["cat_hours"] = np.maximum(0, np.expm1(reg.predict(z, thread_count=1)))
    for name in ["cat_six", "cat_binary"]:
        labels = tr["size"] if name == "cat_six" else tr["size"].eq("Extreme L").astype(int)
        m = CatBoostClassifier(iterations=130, **opts).fit(x, labels)
        idx = list(m.classes_).index("Extreme L" if name == "cat_six" else 1)
        result[name] = m.predict_proba(z, thread_count=1)[:, idx]
        if name == "cat_six":
            result["cat_label"] = m.predict(z, thread_count=1).ravel()


def contexts(tr, q):
    # Лид, стрим и два коэффициента Жаккара. Более свежие примеры первыми при равенстве.
    def same(f):
        a = q[f].to_numpy()[:, None]
        return ((a == tr[f].to_numpy()[None, :]) & (a != "")).astype(float)

    def jac(f):
        u = q[f].map(tags)
        v = tr[f].map(tags)
        return np.array([[len(i & j) / max(1, len(i | j)) for j in v] for i in u])

    lead, systems = same("lead"), jac("systems")
    sim = 0.3 * lead + 0.15 * same("stream") + 0.3 * systems + 0.25 * jac("teams")
    close = ((lead > 0) & (systems >= 0.5)).sum(axis=1)
    extreme = tr["size"].eq("Extreme L").to_numpy()
    xl = tr["size"].eq("XL").to_numpy()
    assert extreme.sum() > 0 and xl.sum() > 0
    for i, ranking in enumerate(np.argsort(-sim, axis=1, kind="stable")):
        # 1/8 Extreme L, 2/8 XL и 5/8 более мелких. Ни одного повтора в контексте.
        p = min(
            8 if close[i] >= 12 else 16, extreme.sum(), xl.sum() // 2, (~(xl | extreme)).sum() // 5
        )
        assert p > 0
        adaptive = np.r_[
            ranking[extreme[ranking]][:p],
            ranking[xl[ranking]][: 2 * p],
            ranking[~(extreme | xl)[ranking]][: 5 * p],
        ]
        assert len(np.unique(adaptive)) == 8 * p
        yield np.sort(ranking[: 8 * p]), np.sort(adaptive)


def personal(net, x, z, y, ids):
    lengths = np.array([len(row) for row in ids])
    out = np.empty(len(ids))
    for k in np.unique(lengths):
        group = np.flatnonzero(lengths == k)
        for start in range(0, len(group), 6):
            ix = group[start : start + 6]
            a = np.stack([ids[i] for i in ix])
            out[ix] = forward(net, x[a], y[a], z[ix, None], 2)[:, 0, 1]
    return out


def evaluate(net, h, fold):
    left, right = PERIODS[fold]
    tr = h[h.release < left].copy()
    te = h[(h.start >= left) & (h.start < right)].copy()
    assert tr.release.max() < te.start.min() and set(tr.key).isdisjoint(te.key)
    result = pd.DataFrame(
        {"key": te.key, "fold": fold, "y": te["size"].eq("Extreme L").astype(int)}
    )
    q = te[FIELDS].copy()
    x = features(tr)
    z = features(q).reindex(columns=x.columns, fill_value=0)
    cat_scores(x, z, tr, result)
    tr = tr.sort_values(["release", "key"], ascending=[False, True])
    x = x.loc[tr.index].to_numpy(float)
    z = z.to_numpy(float)
    mean, sd = x.mean(0), x.std(0)
    sd[sd < 1e-6] = 1
    x, z = [np.clip((v - mean) / sd, -5, 5).astype("float32") for v in [x, z]]
    six = tr["size"].map(LABELS.index).to_numpy()
    y = (six == 5).astype(int)
    print(f"{fold} train {len(tr)} ({sum(y)} E) test {len(q)} ({result.y.sum()} E)", flush=True)
    for name, lbl, n in [
        ("tab_binary", y, 2),
        ("tab_six", six, 6),
        ("tab_xl_plus", (six >= 4).astype(int), 2),
    ]:
        scores = forward(net, x[None], lbl[None], z[None], n)[0]
        result[name] = scores[:, -1]
        if n == 6:
            result["tab_label"] = np.array(LABELS)[scores.argmax(1)]
    # Один и тот же бюджет и равный размер контекста у двух местных вариантов.
    near, adaptive = zip(*contexts(tr, q))
    result["k"] = list(map(len, near))
    result["near_E"] = [int(sum(y[idx])) for idx in near]
    result["adaptive_E"] = [int(sum(y[idx])) for idx in adaptive]
    result["tab_near"] = personal(net, x, z, y, near)
    result["tab_adaptive"] = personal(net, x, z, y, adaptive)
    result["mixed_rank"] = (
        result["cat_binary"].rank(pct=True) + result["tab_binary"].rank(pct=True)
    ) / 2
    assert result.notna().all().all()
    result.to_csv(OUT / f"{fold}.csv", index=False)
    return dict(train=len(tr), train_extreme=int(sum(y)), n=len(q), extreme=int(result.y.sum()))


def main():
    book = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Хакатон_инициативы.xls"
    h = read_history(book)
    print("history", len(h), h["size"].eq("Extreme L").sum(), flush=True)
    start = time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    net = load_net("classification")
    OUT.mkdir(exist_ok=True)
    meta = dict(
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        dtype=str(next(net.parameters()).dtype),
        source=COMMIT,
        revision=REVISION,
        weight=WEIGHTS["classification"],
        periods={},
    )
    print(meta["device"], meta["dtype"], flush=True)
    for fold in PERIODS:
        meta["periods"][fold] = evaluate(net, h, fold)
        print(f"saved {fold}, elapsed {time.monotonic() - start:.1f} s", flush=True)
    meta["peak_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    meta["seconds"] = round(time.monotonic() - start, 1)
    (OUT / "device.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("done", meta["peak_MiB"], flush=True)


if __name__ == "__main__":
    main()
