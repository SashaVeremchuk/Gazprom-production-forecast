# -*- coding: utf-8 -*-
"""
Интерфейс решения «Прогноз месячной добычи нефти и газа по месторождению Volve».
Запуск:  streamlit run app.py
"""
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
DATA_FILE = BASE / "data" / "data.xlsx"

WINDOWS = {1: ("2009-12-01", "2010-01-01"), 2: ("2011-12-01", "2012-01-01"), 3: ("2013-12-01", "2014-01-01"),
           4: ("2014-12-01", "2015-01-01"), 5: ("2015-12-01", "2016-01-01")}
MODELS = {"ens": "Ансамбль (итоговая модель)", "tcn": "TCN (нейросеть)", "arps": "Кривая Арпса",
          "trend": "Тренд месторождения"}
FLUIDS = {"oil": "Нефть", "gas": "Газ"}
UNITS = {"oil": (1e3, "тыс. ст. м³"), "gas": (1e6, "млн ст. м³")}
INK, INK2 = "#191919", "#666666"
COLORS = {"ens": "#6a4ce2", "tcn": "#257de0", "arps": "#f47230", "trend": "#00b894"}
TRAIN_SHADE, TEST_SHADE = "#ece8f8", "#cdeee4"

st.set_page_config(page_title="Прогноз добычи Volve", page_icon="🛢️", layout="wide")


# ----------------------------------------------------------------------------- данные
@st.cache_data(show_spinner=False)
def load_saved_results():
    """Готовые результаты, которые сохранил ноутбук (папка results/)."""
    if not (RESULTS / "window_1.csv").exists():
        return None
    tables = {k: pd.read_csv(RESULTS / f"window_{k}.csv", parse_dates=["date"]) for k in WINDOWS}
    metrics = pd.read_csv(RESULTS / "metrics_windows.csv")
    rms = pd.read_csv(RESULTS / "rms_wape.csv")
    return tables, metrics, rms


@st.cache_data(show_spinner=False)
def prepare_data(file_bytes):
    """Читает Excel в формате задания и готовит суточные ряды скважин."""
    import forecast_core as fc
    daily = fc.load_data(BytesIO(file_bytes))
    grid = fc.production_grid(daily)
    mw = fc.monthly_from_grid(grid)
    field = fc.field_monthly(daily)
    return grid, mw, field


@st.cache_data(show_spinner=False)
def compute_forecast(file_bytes, cut, n_seeds):
    """Обучает TCN на данных до месяца cut и строит прогноз на 6 месяцев (все модели)."""
    import forecast_core as fc
    grid, mw, field = prepare_data(file_bytes)
    res = fc.run_window(grid, mw, field, pd.Timestamp(cut), seeds=fc.SEEDS[:n_seeds])
    return res["table"]


def window_wape(table, model, fluid, part):
    t = table[(table["part"] == part)].dropna(subset=[f"fact_{fluid}", f"{model}_{fluid}"])
    t = t[t[f"fact_{fluid}"] > 0]
    if t.empty:
        return None
    return float(np.sum(np.abs(t[f"fact_{fluid}"] - t[f"{model}_{fluid}"])) / np.sum(t[f"fact_{fluid}"]) * 100)


# ----------------------------------------------------------------------------- графики
def profile_chart(table, model, fluid, title):
    k, unit = UNITS[fluid]
    t = table[table["date"] >= table.loc[table[f"fact_{fluid}"].fillna(0) > 0, "date"].min()]
    test = t[t["part"] == "test"]
    start = test["date"].min()
    end = test["date"].max() + pd.offsets.MonthEnd(0)
    fig = go.Figure()
    fig.add_vrect(x0=t["date"].min(), x1=start, fillcolor=TRAIN_SHADE, opacity=1, layer="below", line_width=0)
    fig.add_vrect(x0=start, x1=end, fillcolor=TEST_SHADE, opacity=1, layer="below", line_width=0)
    if model == "ens" and f"lo_{fluid}" in test:
        fig.add_trace(go.Scatter(x=test["date"], y=test[f"hi_{fluid}"] / k, mode="lines",
                                 line=dict(width=0, color="rgba(0,0,0,0)"), name="80 % интервал",
                                 hovertemplate="верхняя граница: %{y:.1f}<extra></extra>", showlegend=False))
        fig.add_trace(go.Scatter(x=test["date"], y=test[f"lo_{fluid}"] / k, mode="lines",
                                 line=dict(width=0, color="rgba(0,0,0,0)"), fill="tonexty",
                                 fillcolor="rgba(106,76,226,0.22)", name="80 % интервал",
                                 hovertemplate="нижняя граница: %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t["date"], y=t[f"fact_{fluid}"] / k, name="Факт", mode="lines",
                             line=dict(color=INK, width=2), hovertemplate="%{y:.1f}"))
    fig.add_trace(go.Scatter(x=t["date"], y=t[f"{model}_{fluid}"] / k, name="Прогноз", mode="lines",
                             line=dict(color=COLORS[model], width=2, dash="dash"), hovertemplate="%{y:.1f}"))
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)), template="plotly_white",
                      hovermode="x unified", height=430, margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom",
                                  traceorder="normal"),
                      yaxis_title=unit, xaxis=dict(tickformat="%Y-%m"))
    fig.add_annotation(x=start, y=1.0, yref="paper", text="  окно прогноза", showarrow=False, xanchor="left",
                       font=dict(color=INK2, size=11))
    return fig


def error_chart(table, model, fluid):
    k, unit = UNITS[fluid]
    t = table[table["date"] >= table.loc[table[f"fact_{fluid}"].fillna(0) > 0, "date"].min()].copy()
    t["abs"] = (t[f"fact_{fluid}"] - t[f"{model}_{fluid}"]).abs() / k
    t["rel"] = (t["abs"] * k / t[f"fact_{fluid}"].where(t[f"fact_{fluid}"] > 0) * 100).clip(upper=100)
    start = t.loc[t["part"] == "test", "date"].min()
    end = t["date"].max() + pd.offsets.MonthEnd(0)
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Абсолютная ошибка, {unit}",
                                                        "Относительная ошибка, % (выше 100 % обрезано)"))
    for col, y, fmt in [(1, "abs", "%{y:.2f}"), (2, "rel", "%{y:.1f} %")]:
        fig.add_vrect(x0=t["date"].min(), x1=start, fillcolor=TRAIN_SHADE, opacity=1, layer="below", line_width=0,
                      row=1, col=col)
        fig.add_vrect(x0=start, x1=end, fillcolor=TEST_SHADE, opacity=1, layer="below", line_width=0, row=1, col=col)
        fig.add_trace(go.Scatter(x=t["date"], y=t[y], line=dict(color=COLORS[model], width=1.6), showlegend=False,
                                 hovertemplate=fmt, name=""), row=1, col=col)
    fig.update_layout(template="plotly_white", height=300, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    fig.update_xaxes(tickformat="%Y-%m")
    return fig


def forecast_table(table, model, fluid):
    k, unit = UNITS[fluid]
    t = table[table["part"] == "test"].copy()
    out = pd.DataFrame({"Месяц": t["date"].dt.strftime("%Y-%m"),
                        f"Факт, {unit}": t[f"fact_{fluid}"] / k,
                        f"Прогноз, {unit}": t[f"{model}_{fluid}"] / k})
    if model == "ens":
        out[f"Нижняя граница 80 %, {unit}"] = t[f"lo_{fluid}"] / k
        out[f"Верхняя граница 80 %, {unit}"] = t[f"hi_{fluid}"] / k
    out["Ошибка, %"] = (t[f"{model}_{fluid}"] - t[f"fact_{fluid}"]) / t[f"fact_{fluid}"].where(t[f"fact_{fluid}"] > 0) * 100
    return out.round(2)


def show_results(table, model, fluid, title, rms_value=None):
    w_train = window_wape(table, model, fluid, "train")
    w_test = window_wape(table, model, fluid, "test")
    c1, c2, c3 = st.columns(3)
    c1.metric("WAPE на окне обучения", "—" if w_train is None else f"{w_train:.1f} %",
              help="Прогноз на 1 месяц вперёд от каждого месяца истории")
    c2.metric("WAPE на окне прогноза (6 мес.)", "—" if w_test is None else f"{w_test:.1f} %",
              help="Прогноз на 6 месяцев от даты прогноза; «—», если факта ещё нет")
    if rms_value is not None:
        c3.metric("RMS_WAPE по 5 окнам (прогноз)", f"{rms_value:.1f} %",
                  help="Главная метрика задания: корень из среднего квадрата WAPE по контрольным окнам")
    plot_cfg = {"displayModeBar": False}                      # без панели инструментов: интерфейс проще
    st.plotly_chart(profile_chart(table, model, fluid, title), width="stretch", config=plot_cfg)
    st.plotly_chart(error_chart(table, model, fluid), width="stretch", config=plot_cfg)
    st.markdown("**Прогноз на 6 месяцев**")
    tbl = forecast_table(table, model, fluid)
    num_fmt = "%.1f" if fluid == "oil" else "%.2f"
    col_cfg = {c: st.column_config.NumberColumn(format=num_fmt) for c in tbl.columns if c not in ("Месяц", "Ошибка, %")}
    col_cfg["Ошибка, %"] = st.column_config.NumberColumn(format="%+.1f",
                                                         help="Плюс — прогноз выше факта, минус — ниже")
    st.dataframe(tbl, hide_index=True, width="stretch", column_config=col_cfg)
    st.download_button("Скачать таблицу окна (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="forecast_window.csv", mime="text/csv")


# ----------------------------------------------------------------------------- страница
st.title("Прогноз месячной добычи нефти и газа по месторождению")
st.caption("Месторождение Volve · модель TCN по скважинам + тренд месторождения · прогноз на 6 месяцев")

with st.sidebar:
    st.header("Настройки")
    mode = st.radio("Режим", ["Контрольные окна", "Новый прогноз"],
                    help="Контрольные окна — готовые результаты из ноутбука. Новый прогноз — расчёт по выбранной дате.")
    fluid = st.radio("Флюид", list(FLUIDS), format_func=FLUIDS.get, horizontal=True)
    model = st.selectbox("Модель", list(MODELS), format_func=MODELS.get)

if mode == "Контрольные окна":
    saved = load_saved_results()
    with st.sidebar:
        k = st.selectbox("Контрольное окно", list(WINDOWS),
                         format_func=lambda i: f"Окно {i}: {WINDOWS[i][1][:7]} – "
                                               f"{pd.Timestamp(WINDOWS[i][1]) + pd.DateOffset(months=5):%Y-%m}",
                         help="Даты — период прогноза (6 месяцев). Модель обучена на данных до месяца перед ним")
    if saved is None:
        st.warning("Готовых результатов нет: сначала выполните ноутбук production_forecast.ipynb "
                   "(он сохраняет папку results/) или используйте режим «Новый прогноз».")
        st.stop()
    tables, metrics, rms = saved
    r = rms[(rms["model"] == model) & (rms["fluid"] == fluid) & (rms["part"] == "test")]["RMS_WAPE"]
    title = f"Окно {k}: {FLUIDS[fluid].lower()}, месячная добыча по месторождению — {MODELS[model]}"
    show_results(tables[k], model, fluid, title, float(r.iloc[0]) if len(r) else None)
    with st.expander("Сравнение моделей по всем окнам (RMS_WAPE, %)"):
        view = rms.assign(Модель=rms["model"].map(MODELS), Флюид=rms["fluid"].map(FLUIDS),
                          Часть=rms["part"].map({"train": "окно обучения", "test": "окно прогноза"}))
        cmp_tbl = view.pivot_table(index="Модель", columns=["Флюид", "Часть"], values="RMS_WAPE")
        cmp_tbl = cmp_tbl.reindex(index=list(MODELS.values()),
                                  columns=[(f, p) for f in ("Нефть", "Газ") for p in ("окно обучения", "окно прогноза")])
        st.dataframe(cmp_tbl.round(1), width="stretch")
        st.caption("RMS_WAPE — корень из среднего квадрата WAPE по пяти контрольным окнам. "
                   "Окно обучения — прогноз на 1 месяц вперёд, окно прогноза — на 6 месяцев.")
else:
    with st.sidebar:
        upload = st.file_uploader("Excel-файл в формате задания (необязательно)", type=["xlsx"],
                                  help="Нужен лист «Daily Production Data» с теми же колонками. Без файла берутся данные Volve.")
    file_bytes = upload.getvalue() if upload is not None else DATA_FILE.read_bytes()
    try:
        with st.spinner("Читаю данные…"):
            grid, mw, field = prepare_data(file_bytes)
    except Exception as err:
        st.error("Не удалось прочитать файл. Нужен Excel с листом «Daily Production Data» и колонками "
                 "DATEPRD, NPD_WELL_BORE_NAME, ON_STREAM_HRS, BORE_OIL_VOL, BORE_GAS_VOL, BORE_WAT_VOL, FLOW_KIND "
                 f"(как в файле задания). Подробности: {err}")
        st.stop()
    prod_months = field.index[field["oil"] > 0]
    choices = list(prod_months[prod_months >= prod_months[0] + pd.DateOffset(months=12)]) if len(prod_months) else []
    if not choices:
        st.error("В файле меньше 13 месяцев с добычей нефти — этого мало, чтобы обучить модель.")
        st.stop()
    with st.sidebar:
        cut = st.select_slider("Последний месяц истории", options=choices, value=choices[-1],
                               format_func=lambda d: d.strftime("%Y-%m"))
        n_seeds = st.slider("Запусков нейросети", 1, 5, 3, help="Больше запусков — стабильнее прогноз, но дольше расчёт")
        run = st.button("Рассчитать прогноз", type="primary", width="stretch")
    st.info(f"Модель обучится на данных до {cut:%Y-%m} включительно и спрогнозирует "
            f"{(cut + pd.DateOffset(months=1)):%Y-%m} – {(cut + pd.DateOffset(months=6)):%Y-%m}. "
            "Если факт за эти месяцы есть в файле, он будет показан для сравнения.")
    key = (hash(file_bytes), str(cut), n_seeds)
    if run:
        try:
            with st.spinner("Обучаю нейросеть и строю прогноз (обычно 20–60 секунд)…"):
                st.session_state["new_forecast"] = (key, compute_forecast(file_bytes, str(cut.date()), n_seeds))
        except Exception as err:
            st.error(f"Прогноз построить не удалось: {err}")
            st.stop()
    stored = st.session_state.get("new_forecast")
    if stored and stored[0] == key:
        title = f"Прогноз от {cut:%Y-%m}: {FLUIDS[fluid].lower()}, месячная добыча по месторождению — {MODELS[model]}"
        show_results(stored[1], model, fluid, title)
    else:
        st.write("Выберите месяц и нажмите **«Рассчитать прогноз»**.")
