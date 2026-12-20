import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


COLORS = ["#00856F", "#7554C9"]


def read_sample(upload, label):
    """Читаем CSV и оставляем для расчётов только числовые прогнозы."""
    try:
       
        upload.seek(0)
        header = upload.readline()
        sep = "," if b"," in header and b";" not in header else ";"
        upload.seek(0)
        df = pd.read_csv(upload, sep=sep, encoding="utf-8-sig", skip_blank_lines=False)
    except (OSError, ValueError):
        st.error("Не удалось прочитать CSV. Проверьте заголовок, разделитель и кодировку UTF-8.")
        st.stop()

    if df.empty or not isinstance(df.index, pd.RangeIndex):
        st.error("Проверьте, что в CSV есть данные и число столбцов совпадает с заголовком.")
        st.stop()

    
    names = df.columns.str.strip().str.lower().tolist()
    index = None
    for name in ["predicted_price", "prediction", "predictions", "y_pred"]:
        if name in names:
            index = names.index(name)
            break

    if len(names) == 1 and index == 0:
        column = df.columns[0]
    else:
        column = st.selectbox("Столбец с прогнозом", df.columns, index=index,
                              placeholder="Выберите столбец", key=f"{label}_{upload.file_id}")
        if column is None:
            st.stop()

    prices = pd.to_numeric(df[column].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    prices = prices[np.isfinite(prices)]
    if prices.empty:
        st.error("В этом столбце нет числовых прогнозов.")
        st.stop()
    if len(prices) < len(df):
        st.warning(f"Исключено строк без числового прогноза — {len(df) - len(prices)}.")
    return df, column, prices


st.set_page_config(page_title="Inside Airbnb · Прогнозы", layout="wide")
st.title("Сравнение прогнозов стоимости проживания за одну ночь на Airbnb")
st.write("Загрузите два файла формата .csv с прогнозами стоимости за ночь в одной валюте")

left, right = st.columns(2)
base_file = left.file_uploader("Базовая выборка", type="csv")
new_file = right.file_uploader("Новая выборка", type="csv")

if base_file is None or new_file is None:
    if base_file is None and new_file is None:
        st.info("После загрузки  файлов  в интерфейсе появятся статистика и графики")
    elif base_file is None:
        st.info("Добавьте базовую выборку для сравнения.")
    else:
        st.info("Добавьте новую выборку для сравнения.")
    st.stop()

with left:
    base_df, base_column, baseline = read_sample(base_file, "baseline")
with right:
    new_df, new_column, current = read_sample(new_file, "current")


left, right = st.columns(2, border=True)
for panel, label, source, prices in [
    (left, ":green[● Базовая выборка]", base_file.name, baseline),
    (right, ":violet[● Новая выборка]", new_file.name, current),
]:
    with panel:
        st.write(f"**{label}** · {source}")
        count, mean, median = st.columns(3)
        count.metric("Объявления", len(prices))
        mean.metric("Средняя цена", f"{prices.mean():.2f}".replace(".", ","))
        median.metric("Медиана", f"{prices.median():.2f}".replace(".", ","))

# Оба графика Altair используют одни и те же цвета для выборок.
samples = {"Базовая": baseline, "Новая": current}
prices = pd.concat(samples, names=["Выборка", "Строка"]).reset_index(name="Цена")
color = alt.Color("Выборка:N", scale=alt.Scale(domain=list(samples), range=COLORS),
                  legend=alt.Legend(title=None, orient="bottom"))
low, high = prices["Цена"].min(), prices["Цена"].max()


left, right = st.columns(2, gap="large")
step = left.number_input("Ширина ценового интервала", min_value=1, value=100, step=10)
budget = right.number_input("Бюджет на ночь", min_value=0.0, value=200.0, step=10.0)
if (high - low) / step > 30:
    step = int(np.ceil((high - low) / 30))
    st.caption(f"Чтобы подписи помещались на графике, ширина интервала увеличена до {step}.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Распределение цен")
    st.caption("Доля объявлений в каждом ценовом интервале")

   
    start = int(np.floor(low / step)) * step
    end = int(np.floor(high / step) + 1) * step
    bins = np.arange(start, end + step, step)
    hist = pd.DataFrame({
        label: pd.cut(values, bins, right=False).value_counts(normalize=True, sort=False)
        for label, values in samples.items()
    })
    hist.index = [f"{a}–{b}" for a, b in zip(bins[:-1], bins[1:])]
    st.bar_chart(hist * 100, stack=False, sort=False, color=COLORS,
                 x_label="Цена за ночь", y_label="Доля, %", height=280)
    st.caption("Нижняя граница входит в интервал, верхняя относится к следующему.")

with right:
    st.subheader("Разброс цен")
    st.caption("Медиана, квартили и выбросы в каждой выборке")
    boxplot = alt.Chart(prices).mark_boxplot(size=48).encode(
        x=alt.X("Выборка:N", title=None),
        y=alt.Y("Цена:Q", title="Цена за ночь"),
        color=color,
    ).properties(height=230)
    st.altair_chart(boxplot, width="stretch")
    st.caption("Линия показывает медиану, прямоугольник — центральные 50% цен, точки — выбросы.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Основные показатели")
    st.caption("Средняя цена, медиана и стандартное отклонение")
    stats = pd.DataFrame({
        "Базовая": baseline.agg(["mean", "median", "std"]),
        "Новая": current.agg(["mean", "median", "std"]),
    })
    stats.index = ["Среднее", "Медиана", "Станд. отклонение"]
    st.bar_chart(stats.round(2), stack=False, sort=False, color=COLORS, height=280)
    if stats.isna().any().any():
        st.caption("Для расчёта стандартного отклонения нужны хотя бы два прогноза.")

with right:
    st.subheader("Доступность по бюджету")
    st.caption("Доля объявлений с прогнозом не выше указанной цены")
   
    shares = pd.crosstab(prices["Цена"], prices["Выборка"], normalize="columns")
    ecdf = shares.sort_index().cumsum().clip(upper=1)
    margin = max((high - low) * 0.03, 1)
    ecdf.loc[low - margin] = 0
    ecdf.loc[high + margin] = 1
    curves = ecdf.sort_index().reset_index().melt(id_vars="Цена", value_name="Доля")
    chart = alt.Chart(curves).mark_line(interpolate="step-after").encode(
        x=alt.X("Цена:Q", title="Бюджет на ночь", scale=alt.Scale(zero=False)),
        y=alt.Y("Доля:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=color,
        tooltip=["Выборка:N", "Цена:Q", alt.Tooltip("Доля:Q", format=".1%")],
    ).properties(height=240)
    # Отмечаем выбранный бюджет, если он попадает в диапазон графика.
    if low - margin <= budget <= high + margin:
        marker = alt.Chart(pd.DataFrame({"Цена": [budget]})).mark_rule(
            color="#71717A", strokeDash=[5, 4]
        ).encode(x="Цена:Q")
        chart = chart + marker
    st.altair_chart(chart, width="stretch")
    base_share = f"{(baseline <= budget).mean():.1%}".replace(".", ",")
    new_share = f"{(current <= budget).mean():.1%}".replace(".", ",")
    st.write(f"В указанный бюджет укладываются **{base_share}** объявлений "
             f"базовой выборки и **{new_share}** новой.")

for label, diff in [("Средняя цена", current.mean() - baseline.mean()),
                    ("Медианная цена", current.median() - baseline.median())]:
    if round(diff, 2) == 0:
        st.write(f"{label} одинакова в обеих выборках.")
    else:
        direction = "выше" if diff > 0 else "ниже"
        amount = f"{abs(diff):.2f}".replace(".", ",")
        st.write(f"{label} в новой выборке **{direction} на {amount}**.")

st.subheader("Сравнение выборок")
summary = pd.DataFrame({"Базовая": baseline.describe(), "Новая": current.describe()})
summary.index = ["Объявления", "Среднее", "Стандартное отклонение", "Минимум",
                 "Первый квартиль (25%)", "Медиана (50%)", "Третий квартиль (75%)", "Максимум"]
summary.loc["Отрицательные прогнозы"] = [(baseline < 0).sum(), (current < 0).sum()]
summary.loc["Доля отрицательных прогнозов, %"] = [(baseline < 0).mean() * 100, (current < 0).mean() * 100]
summary["Разница"] = summary["Новая"] - summary["Базовая"]
summary.index.name = "Показатель"
summary = summary.round(2)
st.dataframe(summary, height="content")
st.caption("Разница — новая выборка минус базовая. Для долей она выражена в процентных пунктах.")
if (baseline < 0).any() or (current < 0).any():
    st.caption("Отрицательные прогнозы включены в расчёты. Ridge может выдавать значения ниже нуля.")
st.download_button("Скачать сравнение в CSV", summary.to_csv(sep=";", decimal=",").encode("utf-8-sig"),
                   file_name="airbnb_comparison.csv", mime="text/csv", icon=":material/download:")

with st.expander("Посмотреть исходные данные", icon=":material/table_view:"):
    left, right = st.columns(2)
    for panel, label, df, column, prices in [
        (left, "Базовая", base_df, base_column, baseline),
        (right, "Новая", new_df, new_column, current),
    ]:
        panel.write(f"**{label} выборка** · {column}")
        panel.caption(f"Строк — {len(df)} · Пропусков — {df[column].isna().sum()} · Исключено — {len(df) - len(prices)}")
        panel.dataframe(df, hide_index=True, height=250)
