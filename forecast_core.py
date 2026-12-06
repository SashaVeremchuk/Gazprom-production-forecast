# -*- coding: utf-8 -*-
"""
Общий модуль решения «Прогноз месячной добычи нефти и газа по месторождению Volve».

Здесь собраны все функции, которые использует итоговый ноутбук и Streamlit-интерфейс:
подготовка данных, признаки для нейросети, модель TCN, кривая Арпса, тренд месторождения,
ансамбль, метрики и полный расчёт по контрольному окну.

Код в ноутбуке и в этом файле одинаковый: ноутбук собирается из этих же блоков.
"""
# %% [setup]
import os

# Настройки для воспроизводимости: одинаковый результат при каждом запуске на CPU
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

# Названия колонок исходного файла
DATE, WELL = "DATEPRD", "NPD_WELL_BORE_NAME"
OIL, GAS, WAT, HRS, WI = "BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL", "ON_STREAM_HRS", "BORE_WI_VOL"

# Основные параметры решения
BLOCK_DAYS = 30        # длина «месяца» для нейросети, сут
LOOKBACK = 12          # сколько месяцев истории видит модель
HORIZON = 6            # горизонт прогноза, мес
MIN_UPTIME = 0.3       # месяц с работой меньше 30 % времени не используем для оценки дебита
ANCHOR_N = 6           # базовый уровень дебита = медиана последних 6 рабочих месяцев
STRIDE_DAYS = 3        # шаг сдвига окна при нарезке обучающих примеров, сут
SEEDS = (42, 43, 44, 45, 46)   # 5 запусков нейросети с разными seed, прогнозы усредняются

# Контрольные окна из задания (рисунок 1): последний месяц обучения и первый месяц прогноза
WINDOWS = {
    1: ("2009-12-01", "2010-01-01"),
    2: ("2011-12-01", "2012-01-01"),
    3: ("2013-12-01", "2014-01-01"),
    4: ("2014-12-01", "2015-01-01"),
    5: ("2015-12-01", "2016-01-01"),
}
TRAIN_START = "2007-09-01"
FLUIDS = {"oil": "Нефть", "gas": "Газ"}
MODELS = {"tcn": "TCN", "arps": "Арпс", "trend": "Тренд месторождения", "ens": "Ансамбль (итог)"}


# %% [prep_clean]
def clean_daily(daily_raw):
    """Минимальная очистка суточных данных, нужная для расчёта добычи."""
    d = daily_raw.copy()
    d[DATE] = pd.to_datetime(d[DATE])
    d = d.sort_values([WELL, DATE]).reset_index(drop=True)
    # Время работы: пропуск = скважина не работала; больше 24 ч бывает в день перевода часов
    d[HRS] = d[HRS].fillna(0).clip(0, 24)
    # Отрицательные объёмы физически невозможны
    for c in [OIL, GAS, WAT, WI]:
        if c in d.columns:
            d[c] = d[c].clip(lower=0)
    # Добыча есть, а часов 0 — ошибка в часах (соседние дни по 24 ч): ставим 24 ч
    bad_hours = (d[HRS] == 0) & (d[OIL] > 0)
    d.loc[bad_hours, HRS] = 24.0
    return d


# %% [prep_grid]
def production_grid(daily):
    """Суточная таблица по каждой добывающей скважине: нефть, газ, вода, часы работы.
    Дни без записи внутри периода жизни скважины заполняются нулями (скважина стояла)."""
    p = daily[daily["FLOW_KIND"] == "production"]
    grid = {}
    for well, g in p.groupby(WELL):
        g = g.groupby(DATE)[[OIL, GAS, WAT, HRS]].sum()
        if g[OIL].sum() <= 0:
            continue
        first_day = g.index[g[OIL] > 0][0]
        days = pd.date_range(first_day, g.index.max(), freq="D")
        g = g.reindex(days).fillna(0.0)
        g.columns = ["oil", "gas", "water", "hrs"]
        grid[well] = g
    return grid


def monthly_from_grid(grid):
    """Месячная таблица по скважинам: объёмы, часы, доля времени работы, суточный дебит."""
    rows = []
    for well, g in grid.items():
        m = g.resample("MS").sum()
        m["well"] = well
        rows.append(m)
    mw = pd.concat(rows).rename_axis("date").reset_index()
    mw["days"] = mw["date"].dt.days_in_month
    mw["uptime"] = (mw["hrs"] / (24 * mw["days"])).clip(0, 1)
    mw["op_days"] = mw["hrs"] / 24
    with np.errstate(divide="ignore", invalid="ignore"):
        mw["rate_oil"] = np.where(mw["op_days"] > 0, mw["oil"] / mw["op_days"], np.nan)
        mw["rate_gas"] = np.where(mw["op_days"] > 0, mw["gas"] / mw["op_days"], np.nan)
        mw["wc"] = np.where(mw["oil"] + mw["water"] > 0, mw["water"] / (mw["oil"] + mw["water"]), np.nan)
    return mw


def field_monthly(daily, start=None, end=None):
    """Фактическая месячная добыча по месторождению (сумма по всем скважинам)."""
    p = daily[daily["FLOW_KIND"] == "production"]
    f = p.set_index(DATE)[[OIL, GAS]].resample("MS").sum()
    f.columns = ["oil", "gas"]
    start = start or daily[DATE].min().to_period("M").to_timestamp()
    end = end or daily[DATE].max()
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.offsets.MonthBegin(0), freq="MS")
    idx = idx[idx <= pd.Timestamp(end)]
    return f.reindex(idx).fillna(0.0)


# %% [blocks]
def block_stats(g, end_dates, n_back, n_fwd, cut=None):
    """Нарезает суточный ряд одной скважины на 30-дневные блоки («месяцы»).

    Для каждой даты окончания e: n_back блоков истории (…, e-30, e] и n_fwd блоков будущего.
    Возвращает словарь массивов размера [число дат, n_back + n_fwd]:
    дебиты нефти/газа/жидкости на рабочие сутки (лог), обводнённость, доля работы и флаги."""
    t0 = g.index[0]
    vals = g[["oil", "gas", "water", "hrs"]].to_numpy(dtype=float)
    cs = np.vstack([np.zeros((1, 4)), np.cumsum(vals, axis=0)])
    n = len(g)
    e_pos = np.asarray((pd.DatetimeIndex(end_dates) - t0).days, dtype=int)
    offs = np.arange(-n_back, n_fwd + 1) * BLOCK_DAYS
    hi = e_pos[:, None] + offs[None, 1:] + 1
    lo = e_pos[:, None] + offs[None, :-1] + 1
    valid = (lo >= 0) & (hi <= n)
    if cut is not None:
        valid &= hi <= (pd.Timestamp(cut) - t0).days + 1
    hi_c, lo_c = np.clip(hi, 0, n), np.clip(lo, 0, n)
    s = cs[hi_c] - cs[lo_c]
    oil, gas, wat, hrs = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    days = np.maximum(hi_c - lo_c, 1)
    up = hrs / (24.0 * days)
    op_days = np.maximum(hrs / 24.0, 1e-9)
    obs = valid & (up >= MIN_UPTIME) & (oil > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        l_oil = np.where(obs, np.log(oil / op_days), np.nan)
        l_gas = np.where(obs & (gas > 0), np.log(gas / op_days), np.nan)
        l_liq = np.where(obs, np.log((oil + wat) / op_days), np.nan)
        wc = np.where(obs, wat / (oil + wat), np.nan)
    age = (e_pos[:, None] + offs[None, 1:]) / 365.0
    return {"valid": valid, "obs": obs, "up": np.where(valid, up, 0.0), "l_oil": l_oil,
            "l_gas": l_gas, "l_liq": l_liq, "wc": wc, "age": age}


# %% [features]
def _ffill_rows(a):
    """Протягивает последнее известное значение вперёд (и первое назад) по каждой строке."""
    return pd.DataFrame(a.T).ffill().bfill().to_numpy().T


def _anchor(a, n=ANCHOR_N):
    """Базовый уровень: медиана последних n наблюдённых значений в строке."""
    out = np.full(len(a), np.nan)
    for i, row in enumerate(a):
        v = row[~np.isnan(row)]
        if len(v):
            out[i] = np.median(v[-n:])
    return out


def make_features(bs, n_back=LOOKBACK):
    """Признаки для TCN по истории (первые n_back блоков) и базовые уровни (якоря)."""
    past = slice(0, n_back)
    a_oil, a_gas, a_liq = (_anchor(bs[k][:, past]) for k in ("l_oil", "l_gas", "l_liq"))
    valid = bs["valid"][:, past].astype(float)
    feats = [
        np.nan_to_num(_ffill_rows(bs["l_oil"][:, past]) - a_oil[:, None]),   # дебит нефти отн. уровня
        np.nan_to_num(_ffill_rows(bs["l_gas"][:, past]) - a_gas[:, None]),   # дебит газа отн. уровня
        np.nan_to_num(_ffill_rows(bs["l_liq"][:, past]) - a_liq[:, None]),   # дебит жидкости отн. уровня
        np.nan_to_num(_ffill_rows(bs["wc"][:, past])),                       # обводнённость, доли
        bs["up"][:, past],                                                   # доля времени работы
        bs["obs"][:, past].astype(float),                                    # 1 = месяц пригоден для оценки дебита
        valid,                                                               # 1 = скважина уже существовала
        np.clip(bs["age"][:, past], 0, None) / 10.0,                         # возраст скважины, десятки лет
    ]
    X = np.stack(feats, axis=-1) * valid[..., None]
    anchors = {"oil": a_oil, "gas": a_gas, "liq": a_liq}
    ok = ~np.isnan(a_oil) & ~np.isnan(a_gas)
    return X.astype("float32"), anchors, ok


def make_targets(bs, anchors, n_back=LOOKBACK, n_fwd=HORIZON):
    """Цели: изменение логарифма дебита нефти и газа в следующие n_fwd месяцев относительно якоря."""
    fut = slice(n_back, n_back + n_fwd)
    y = np.concatenate([bs["l_oil"][:, fut] - anchors["oil"][:, None],
                        bs["l_gas"][:, fut] - anchors["gas"][:, None]], axis=1)
    mask = (~np.isnan(y)).astype("float32")
    return np.nan_to_num(y).astype("float32"), mask


# %% [dataset]
def build_dataset(grid, cut, stride=STRIDE_DAYS):
    """Обучающие примеры по всем скважинам из grid: только данные до конца месяца cut."""
    cut_end = pd.Timestamp(cut) + pd.offsets.MonthEnd(0)
    Xs, Ys, Ms, Ds, Ws = [], [], [], [], []
    for well, g in grid.items():
        g = g.loc[:cut_end]
        if len(g) < 2 * BLOCK_DAYS:
            continue
        ends = pd.date_range(g.index[0] + pd.Timedelta(days=2 * BLOCK_DAYS), cut_end, freq=f"{stride}D")
        if len(ends) == 0:
            continue
        bs = block_stats(g, ends, LOOKBACK, HORIZON, cut=cut_end)
        X, anchors, ok = make_features(bs)
        Y, M = make_targets(bs, anchors)
        keep = ok & (M.sum(axis=1) > 0)
        Xs.append(X[keep]); Ys.append(Y[keep]); Ms.append(M[keep])
        Ds.append(np.asarray(ends[keep], dtype="datetime64[ns]")); Ws += [well] * int(keep.sum())
    return (np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ms),
            np.concatenate(Ds), np.array(Ws))


# %% [tcn]
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def masked_huber(y_true, y_pred):
    """Функция потерь Хьюбера, которая не учитывает отсутствующие цели (маска во второй половине y_true)."""
    k = 2 * HORIZON
    y, m = y_true[:, :k], y_true[:, k:]
    err = tf.abs(y - y_pred)
    delta = 0.2
    loss = tf.where(err < delta, 0.5 * err ** 2 / delta, err - 0.5 * delta)
    return tf.reduce_sum(loss * m) / tf.maximum(tf.reduce_sum(m), 1.0)


def build_tcn(n_features, lookback=LOOKBACK, horizon=HORIZON, filters=32, kernel_size=3,
              dilations=(1, 2, 4), dropout=0.2):
    """TCN: остаточные блоки из причинных расширенных свёрток (как в приложенном ноутбуке),
    на выходе 2 × horizon чисел: изменения лог-дебита нефти и газа на 1…horizon месяцев."""
    inp = keras.Input(shape=(lookback, n_features))
    x = inp
    for d in dilations:
        skip = x
        y = layers.Conv1D(filters, kernel_size, padding="causal", dilation_rate=d, activation="relu")(x)
        y = layers.Dropout(dropout)(y)
        y = layers.Conv1D(filters, kernel_size, padding="causal", dilation_rate=d, activation="relu")(y)
        y = layers.Dropout(dropout)(y)
        if skip.shape[-1] != filters:
            skip = layers.Conv1D(filters, 1)(skip)
        x = layers.Activation("relu")(layers.Add()([skip, y]))
    x = layers.Cropping1D((lookback - 1, 0))(x)     # берём выход на последнем месяце окна
    x = layers.Flatten()(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(2 * horizon)(x)
    return keras.Model(inp, out, name="TCN")


def train_tcn(X, Y, M, dates, seeds=SEEDS, epochs=150, patience=15, batch_size=64,
              lr=1e-3, val_share=0.15, verbose=0):
    """Обучает несколько TCN с разными seed. Валидация — последние 15 % примеров по времени
    (с зазором 30 суток), остановка обучения, когда ошибка на валидации перестала падать."""
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
    thr = pd.Series(dates).quantile(1 - val_share).to_datetime64()
    tr = dates < thr - np.timedelta64(BLOCK_DAYS, "D")
    va = dates >= thr
    ym = np.concatenate([Y, M], axis=1)
    models, histories = [], []
    for s in seeds:
        keras.utils.set_random_seed(int(s))
        model = build_tcn(X.shape[-1])
        model.compile(optimizer=keras.optimizers.Adam(lr), loss=masked_huber)
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
        h = model.fit(X[tr], ym[tr], validation_data=(X[va], ym[va]), epochs=epochs,
                      batch_size=batch_size, verbose=verbose, callbacks=[stop])
        models.append(model)
        histories.append(h.history)
    return models, histories


def predict_ensemble(models, X):
    """Средний прогноз нескольких обученных TCN (для маленьких массивов — прямой вызов, так быстрее)."""
    X = np.asarray(X, dtype="float32")
    if len(X) <= 512:
        return np.mean([m(X, training=False).numpy() for m in models], axis=0)
    return np.mean([m.predict(X, verbose=0, batch_size=2048) for m in models], axis=0)


# %% [forecast_helpers]
def month_end(ts):
    return pd.Timestamp(ts) + pd.offsets.MonthEnd(0)


def expected_uptime(mw_well, origin):
    """Ожидаемая доля времени работы: медиана за последние 12 месяцев до даты прогноза."""
    h = mw_well[mw_well["date"] <= pd.Timestamp(origin)].tail(12)
    return float(h["uptime"].median()) if len(h) else 0.0


def is_active(mw_well, origin, months=3):
    """Скважина действующая, если давала нефть хотя бы в одном из последних 3 месяцев."""
    h = mw_well[mw_well["date"] <= pd.Timestamp(origin)].tail(months)
    return len(h) > 0 and h["oil"].sum() > 0


# %% [forecast]
def tcn_forecast_origins(models, grid, mw, origins, horizon=HORIZON):
    """Прогноз TCN для каждой действующей скважины от каждой даты прогноза (конец месяца origin).
    Возвращает таблицу: скважина, дата прогноза, месяц, горизонт, нефть и газ (ст. м³ за месяц)."""
    rows, X_all, meta = [], [], []
    origins = [pd.Timestamp(o) for o in origins]
    for well, g in grid.items():
        mw_w = mw[mw["well"] == well]
        ok_orig = [o for o in origins if g.index[0] <= month_end(o) and is_active(mw_w, o)]
        if not ok_orig:
            continue
        ends = [month_end(o) for o in ok_orig]
        bs = block_stats(g, ends, LOOKBACK, 0, cut=None)
        # не используем дни после даты прогноза: обрезаем блоки по концу месяца origin
        X, anchors, ok = make_features(bs)
        for i, o in enumerate(ok_orig):
            if not ok[i]:
                continue
            X_all.append(X[i]); meta.append((well, o, anchors["oil"][i], anchors["gas"][i], expected_uptime(mw_w, o)))
    if not X_all:
        return pd.DataFrame(columns=["well", "origin", "date", "h", "oil", "gas"])
    P = predict_ensemble(models, np.stack(X_all))
    for (well, o, a_o, a_g, up), p in zip(meta, P):
        for h in range(1, horizon + 1):
            dt = o + pd.DateOffset(months=h)
            days = dt.days_in_month
            rows.append((well, o, dt, h, np.exp(a_o + p[h - 1]) * up * days,
                         np.exp(a_g + p[HORIZON + h - 1]) * up * days))
    return pd.DataFrame(rows, columns=["well", "origin", "date", "h", "oil", "gas"])


def tcn_recursive_well(models, g, mw_well, origin, n_months=12):
    """Рекурсивный прогноз одной скважины на n_months: прогноз на 6 мес. добавляется к истории
    как «факт», и модель прогнозирует следующие 6 мес. Дебит жидкости считаем постоянным,
    поэтому при падении нефти обводнённость растёт."""
    end = month_end(origin)
    bs = block_stats(g, [end], LOOKBACK, 0)
    hist = {k: v[0].copy() for k, v in bs.items()}
    up = expected_uptime(mw_well, origin)
    out_oil, out_gas = [], []
    while len(out_oil) < n_months:
        cur = {k: v[None, -LOOKBACK:] for k, v in hist.items()}
        X, anchors, _ = make_features(cur)
        p = predict_ensemble(models, X)[0]
        l_oil = anchors["oil"][0] + p[:HORIZON]
        l_gas = anchors["gas"][0] + p[HORIZON:]
        l_liq = np.maximum(np.full(HORIZON, anchors["liq"][0]), l_oil)
        out_oil += list(np.exp(l_oil)); out_gas += list(np.exp(l_gas))
        ext = {"valid": np.ones(HORIZON, bool), "obs": np.ones(HORIZON, bool), "up": np.full(HORIZON, up),
               "l_oil": l_oil, "l_gas": l_gas, "l_liq": l_liq,
               "wc": np.clip(1 - np.exp(l_oil - l_liq), 0, 0.999),
               "age": hist["age"][-1] + np.arange(1, HORIZON + 1) * BLOCK_DAYS / 365.0}
        hist = {k: np.concatenate([hist[k], ext[k]]) for k in hist}
    dates = pd.date_range(pd.Timestamp(origin) + pd.offsets.MonthBegin(1), periods=n_months, freq="MS")
    days = dates.days_in_month.to_numpy()
    return pd.DataFrame({"date": dates, "oil": np.array(out_oil[:n_months]) * up * days,
                         "gas": np.array(out_gas[:n_months]) * up * days,
                         "rate_oil": out_oil[:n_months], "rate_gas": out_gas[:n_months]})


# %% [arps]
def huber_line(t, y, iters=30, c=1.345):
    """Устойчивая к выбросам прямая y = b0 + b1·t (метод Хьюбера, итеративно перевзвешенные МНК)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    w = np.ones_like(y)
    coef = np.array([y.mean(), 0.0])
    for _ in range(iters):
        sw = np.sqrt(w)
        A = np.vstack([np.ones_like(t), t]).T * sw[:, None]
        coef, *_ = np.linalg.lstsq(A, y * sw, rcond=None)
        r = y - (coef[0] + coef[1] * t)
        s = np.median(np.abs(r)) / 0.6745 + 1e-9
        u = np.abs(r) / (c * s)
        w = np.where(u <= 1, 1.0, 1.0 / u)
    return coef


def arps_fit_well(mw_well, origin, fluid="oil", fit_months=12):
    """Экспоненциальная кривая Арпса q(t) = qi·exp(−D·t) по суточному дебиту за последние 12 рабочих месяцев.
    Возвращает qi (дебит на дату последнего месяца подбора), D (1/мес) и дату последнего месяца."""
    h = mw_well[(mw_well["date"] <= pd.Timestamp(origin)) & (mw_well["uptime"] >= MIN_UPTIME) & (mw_well[fluid] > 0)]
    h = h.tail(fit_months)
    if len(h) == 0:
        return None
    rate = (h[fluid] / h["op_days"]).to_numpy()
    t = ((h["date"] - h["date"].iloc[-1]).dt.days / 30.4375).to_numpy()
    if len(h) < 3:
        return float(np.exp(np.log(rate).mean())), 0.0, h["date"].iloc[-1]
    b0, b1 = huber_line(t, np.log(rate))
    return float(np.exp(b0)), float(max(-b1, 0.0)), h["date"].iloc[-1]   # D >= 0: только падение


def arps_forecast_well(mw_well, origin, n_months=HORIZON, fit_months=12):
    """Прогноз скважины по кривой Арпса: дебит × ожидаемая доля работы × дни месяца."""
    dates = pd.date_range(pd.Timestamp(origin) + pd.offsets.MonthBegin(1), periods=n_months, freq="MS")
    up = expected_uptime(mw_well, origin)
    out = {"date": dates}
    for fluid in ("oil", "gas"):
        fit = arps_fit_well(mw_well, origin, fluid, fit_months)
        if fit is None:
            out[fluid] = np.zeros(n_months)
            continue
        qi, D, t_ref = fit
        t = ((dates - t_ref).days / 30.4375).to_numpy()
        out[fluid] = qi * np.exp(-D * t) * up * dates.days_in_month.to_numpy()
    return pd.DataFrame(out)


def arps_forecast_origins(mw, origins, n_months=HORIZON):
    """Арпс по каждой действующей скважине от каждой даты прогноза (для сравнения с TCN)."""
    rows = []
    for well, mw_w in mw.groupby("well"):
        for o in origins:
            o = pd.Timestamp(o)
            if not is_active(mw_w, o):
                continue
            f = arps_forecast_well(mw_w, o, n_months)
            f["well"], f["origin"], f["h"] = well, o, np.arange(1, n_months + 1)
            rows.append(f)
    return pd.concat(rows, ignore_index=True)


# %% [trend]
def field_trend_forecast(field, origin, n_months=HORIZON, fit_months=12):
    """Тренд месторождения «сверху вниз»: устойчивая экспоненциальная кривая (Арпс без ограничения
    знака D) по суточной добыче месторождения за последние 12 месяцев."""
    origin = pd.Timestamp(origin)
    h = field.loc[:origin].tail(fit_months)
    dates = pd.date_range(origin + pd.offsets.MonthBegin(1), periods=n_months, freq="MS")
    out = {"date": dates}
    for fluid in ("oil", "gas"):
        x = h[h[fluid] > 0]
        if len(x) < 4:
            out[fluid] = np.full(n_months, np.nan)
            continue
        per_day = x[fluid].to_numpy() / x.index.days_in_month.to_numpy()
        t = ((x.index - origin).days / 30.4375).to_numpy()
        b0, b1 = huber_line(t, np.log(per_day))
        tf_ = ((dates - origin).days / 30.4375).to_numpy()
        out[fluid] = np.exp(b0 + b1 * tf_) * dates.days_in_month.to_numpy()
    return pd.DataFrame(out)


def field_trend_origins(field, origins, n_months=HORIZON):
    rows = []
    for o in origins:
        f = field_trend_forecast(field, o, n_months)
        f["origin"], f["h"] = pd.Timestamp(o), np.arange(1, n_months + 1)
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


# %% [metrics]
def mae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mape(y, p):
    """Средняя абсолютная процентная ошибка, % (месяцы с нулевым фактом пропускаются)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = y > 0
    return float(np.mean(np.abs(y[k] - p[k]) / y[k]) * 100)


def wape(y, p):
    """Взвешенная абсолютная процентная ошибка, %: сумма |ошибок| / сумма факта."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)) * 100)


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else np.nan


def rms_wape(values):
    """RMS_WAPE = sqrt(среднее(WAPE_i²)) по контрольным окнам."""
    v = np.asarray(values, float)
    return float(np.sqrt(np.mean(v ** 2)))


def metric_row(y, p):
    return {"MAE": mae(y, p), "MAPE": mape(y, p), "WAPE": wape(y, p), "RMSE": rmse(y, p), "R2": r2(y, p)}


# %% [pipeline]
def _sum_by_origin(df):
    """Складывает прогнозы скважин в прогноз месторождения."""
    return df.groupby(["origin", "date", "h"])[["oil", "gas"]].sum().reset_index()


def run_window(grid, mw, field, cut, start=None, seeds=SEEDS, verbose=0, models=None):
    """Полный расчёт по одному контрольному окну.

    1) обучает TCN на данных всех скважин до конца месяца cut (если модели не переданы);
    2) прогноз на 6 мес.: TCN (по скважинам → сумма), Арпс (по скважинам → сумма), тренд месторождения;
    3) ансамбль = среднее прогнозов TCN и тренда месторождения;
    4) часть окна «обучение» — прогноз на 1 мес. вперёд от каждого предыдущего месяца истории;
    5) 80 %-й доверительный интервал ансамбля по ошибкам ретро-прогнозов на истории."""
    cut = pd.Timestamp(cut)
    start = pd.Timestamp(start) if start is not None else cut + pd.offsets.MonthBegin(1)
    histories = None
    if models is None:
        X, Y, M, D, _ = build_dataset(grid, cut)
        models, histories = train_tcn(X, Y, M, D, seeds=seeds, verbose=verbose)
    mw_cut = mw[mw["date"] <= cut]
    field_cut = field.loc[:cut]
    first_prod = field_cut.index[field_cut["oil"] > 0][0]
    origins = list(pd.date_range(first_prod, cut, freq="MS"))
    # Прогнозы всех моделей от каждой даты прогноза (конец каждого месяца до cut включительно)
    tcn_wells = tcn_forecast_origins(models, grid, mw_cut, origins)
    arps_wells = arps_forecast_origins(mw_cut, origins)
    preds = {"tcn": _sum_by_origin(tcn_wells), "arps": _sum_by_origin(arps_wells),
             "trend": field_trend_origins(field_cut, origins)[["origin", "date", "h", "oil", "gas"]]}
    ens = preds["tcn"].merge(preds["trend"], on=["origin", "date", "h"], how="outer", suffixes=("_a", "_b"))
    for fl in ("oil", "gas"):
        ens[fl] = ens[[f"{fl}_a", f"{fl}_b"]].mean(axis=1)
    preds["ens"] = ens[["origin", "date", "h", "oil", "gas"]]
    # Таблица окна: факт + прогнозы (обучение: на 1 мес. вперёд; прогноз: от cut на 1…6 мес.)
    months = pd.date_range(field.index[0], start + pd.DateOffset(months=HORIZON - 1), freq="MS")
    table = pd.DataFrame({"date": months})
    table["part"] = np.where(table["date"] <= cut, "train", "test")
    fact = field[["oil", "gas"]].rename(columns={"oil": "fact_oil", "gas": "fact_gas"})
    table = table.merge(fact, left_on="date", right_index=True, how="left")
    for key, pdf in preds.items():
        one = pdf[(pdf["h"] == 1) & (pdf["date"] <= cut)][["date", "oil", "gas"]]
        fut = pdf[pdf["origin"] == cut][["date", "oil", "gas"]]
        both = pd.concat([one, fut]).rename(columns={"oil": f"{key}_oil", "gas": f"{key}_gas"})
        table = table.merge(both, on="date", how="left")
    # Доверительный интервал: квантили 10 % и 90 % логарифма «факт / прогноз» по горизонтам 1…6
    retro = preds["ens"][(preds["ens"]["origin"] < cut) & (preds["ens"]["date"] <= cut)]
    retro = retro.merge(fact, left_on="date", right_index=True)
    fut = preds["ens"][preds["ens"]["origin"] == cut].set_index("date")
    for fl in ("oil", "gas"):
        r = retro[(retro[f"fact_{fl}"] > 0) & (retro[fl] > 0)].copy()
        r["err"] = np.log(r[f"fact_{fl}"] / r[fl])
        q = r.groupby("h")["err"].quantile([0.1, 0.9]).unstack()
        q_lo = fut["h"].map(q[0.1]).fillna(r["err"].quantile(0.1)).to_numpy()
        q_hi = fut["h"].map(q[0.9]).fillna(r["err"].quantile(0.9)).to_numpy()
        band = pd.DataFrame({"date": fut.index, f"lo_{fl}": fut[fl].to_numpy() * np.exp(q_lo),
                             f"hi_{fl}": fut[fl].to_numpy() * np.exp(q_hi)})
        table = table.merge(band, on="date", how="left")
    return {"table": table, "models": models, "histories": histories, "preds": preds,
            "tcn_wells": tcn_wells, "arps_wells": arps_wells, "cut": cut, "start": start}


def window_metrics(table, model="ens"):
    """MAE (ст. м³), MAPE (%), WAPE (%), RMSE, R² для частей окна «обучение» и «прогноз», нефть и газ."""
    rows = []
    for fl in ("oil", "gas"):
        for part in ("train", "test"):
            t = table[table["part"] == part].dropna(subset=[f"fact_{fl}", f"{model}_{fl}"])
            t = t[t[f"fact_{fl}"] > 0]
            if len(t) == 0:
                continue
            rows.append({"model": model, "fluid": fl, "part": part, "months": len(t),
                         **metric_row(t[f"fact_{fl}"], t[f"{model}_{fl}"])})
    return pd.DataFrame(rows)


def existing_wells_fact(mw, cut, start, n_months=HORIZON):
    """Факт добычи в окне прогноза только по скважинам, которые работали на дату прогноза
    (без новых скважин, введённых после cut)."""
    active = [w for w, x in mw.groupby("well") if is_active(x, cut)]
    dates = pd.date_range(pd.Timestamp(start), periods=n_months, freq="MS")
    f = mw[mw["well"].isin(active)].groupby("date")[["oil", "gas"]].sum()
    return f.reindex(dates).fillna(0.0)


def load_data(path):
    """Читает Excel-файл задания (лист Daily Production Data) и возвращает очищенные суточные данные."""
    daily_raw = pd.read_excel(path, sheet_name="Daily Production Data")
    return clean_daily(daily_raw)
