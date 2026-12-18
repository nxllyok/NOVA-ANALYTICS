from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from src.data_loader import load_csv
from src.email_report import send_email_report
from src.machine_learning import (
    train_regression_model,
    train_classification_model,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sales_data.csv"
REPORTS_DIR = BASE_DIR / "reports"
C = {
    "bg": "#080F1E",
    "sidebar": "#0D1729",
    "panel": "#111F35",
    "panel2": "#162640",
    "border": "#253854",
    "blue": "#6385FF",
    "cyan": "#42D6D0",
    "text": "#F1F5FC",
    "muted": "#A6B5CC",
    "green": "#53D6A0",
    "red": "#FF7888",
}
COLUMN_TRANSLATION = {
    "date": "Дата",
    "city": "Город",
    "product": "Товар",
    "category": "Категория",
    "quantity": "Количество",
    "unit_price": "Цена за единицу",
    "advertising_cost": "Расходы на рекламу",
    "revenue": "Выручка",
}
VALUE_TRANSLATION = {
    "Laptop": "Ноутбук",
    "Phone": "Телефон",
    "Tablet": "Планшет",
    "Desk": "Письменный стол",
    "Chair": "Стул",
    "Electronics": "Электроника",
    "Furniture": "Мебель",
    "Paris": "Париж",
    "Berlin": "Берлин",
    "Madrid": "Мадрид",
}
st.set_page_config(
    page_title="NOVA ANALYTICS",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root {
    color-scheme: dark;
}
.stApp {
    background: #080F1E;
    color: #F1F5FC;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] {
    background: rgba(8,15,30,0.92);
}
[data-testid="stSidebar"] {
    background: #0D1729;
    border-right: 1px solid #253854;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}
h1, h2, h3, h4 {
    color: #F1F5FC !important;
    letter-spacing: -0.5px;
}
p, label, li {
    color: #C0CCDE;
}
[data-testid="stCaptionContainer"] {
    color: #A6B5CC;
}
[data-testid="stMetric"] {
    background: #111F35;
    border: 1px solid #253854;
    border-radius: 14px;
    padding: 18px 20px;
    min-height: 120px;
}
[data-testid="stMetric"]:hover {
    border-color: #42D6D0;
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(66, 214, 208, 0.10);
}
[data-testid="stMetricLabel"] {
    color: #A6B5CC !important;
    font-size: 0.88rem;
}
[data-testid="stMetricValue"] {
    color: #42D6D0 !important;
    font-weight: 800;
}
[data-testid="stMetricDelta"] {
    font-size: 0.82rem;
}
.stButton > button,
.stDownloadButton > button {
    background: #5275F5;
    color: white;
    border: 1px solid #6385FF;
    border-radius: 9px;
    min-height: 42px;
    font-weight: 700;
    transition: all 0.2s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #42D6D0;
    border-color: #42D6D0;
    color: #080F1E;
}
.stTextInput input,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"],
[data-testid="stDateInput"] input {
    background: #111F35;
    border-color: #253854;
    color: #F1F5FC;
}
.stMultiSelect [data-baseweb="tag"] {
    background: #163B4B !important;
    border: 1px solid #2B777A !important;
    border-radius: 7px !important;
}
.stMultiSelect [data-baseweb="tag"] span {
    color: #E8FFFF !important;
}
[data-testid="stDataFrame"] {
    border: 1px solid #253854;
    border-radius: 12px;
}
[data-testid="stTabs"] button {
    color: #A6B5CC;
}
[data-testid="stFileUploader"] {
    background: #111F35;
    border: 1px dashed #5275F5;
    border-radius: 12px;
    padding: 12px;
}
hr {
    border-color: #253854;
}
.nova-logo {
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: 2px;
    color: #F1F5FC;
}
.nova-dot {
    color: #42D6D0;
}
.nova-eyebrow {
    color: #42D6D0;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}
.nova-subtitle {
    color: #A6B5CC;
    font-size: 0.94rem;
}
.nova-panel {
    background: #111F35;
    border: 1px solid #253854;
    border-radius: 14px;
    padding: 20px;
}
.nova-panel-title {
    color: #A6B5CC;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.nova-highlight {
    color: #42D6D0;
    font-weight: 700;
}
.nova-footer {
    color: #8293AD;
    text-align: center;
    font-size: 0.8rem;
    padding: 18px 0 8px 0;
}
div[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""",
    unsafe_allow_html=True,
)


def prepare_data(source):
    result = source.copy()
    if "date" in result.columns:
        result["date"] = pd.to_datetime(
            result["date"],
            errors="coerce",
        )
    if {"quantity", "unit_price"}.issubset(result.columns):
        result["revenue"] = pd.to_numeric(
            result["quantity"], errors="coerce"
        ) * pd.to_numeric(result["unit_price"], errors="coerce")
    return result


def format_number(value):
    if pd.isna(value):
        return "—"
    return f"{value:,.0f}".replace(",", " ")


def translate_table(frame):
    return frame.replace(VALUE_TRANSLATION).rename(columns=COLUMN_TRANSLATION)


def style_chart(fig):
    fig.update_layout(
        paper_bgcolor=C["panel"],
        plot_bgcolor=C["panel"],
        font=dict(
            family="DM Sans, sans-serif",
            color=C["text"],
            size=12,
        ),
        title_font=dict(size=17, color=C["text"]),
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=C["muted"]),
        ),
        xaxis=dict(
            gridcolor=C["border"],
            zerolinecolor=C["border"],
        ),
        yaxis=dict(
            gridcolor=C["border"],
            zerolinecolor=C["border"],
        ),
    )
    return fig


def section_header(title, description=None):
    st.subheader(title)
    if description:
        st.caption(description)


@st.cache_data
def get_demo_data():
    return load_csv(DATA_PATH)


def load_uploaded_data(uploaded_file):
    if uploaded_file is None:
        return None
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(uploaded_file)
    raise ValueError("Поддерживаются только CSV и Excel-файлы.")


if "active_dataset" not in st.session_state:
    st.session_state.active_dataset = "Демонстрационные данные"
if "uploaded_data" not in st.session_state:
    st.session_state.uploaded_data = None
if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None
with st.sidebar:
    st.markdown(
        '<div class="nova-logo">NOVA<span class="nova-dot">.</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("ПЛАТФОРМА АНАЛИТИКИ")
    st.divider()
    st.markdown("**РАБОЧЕЕ ПРОСТРАНСТВО**")
    page = st.radio(
        "Навигация",
        [
            "Обзор",
            "Аналитика",
            "Data Studio",
            "Качество данных",
            "Machine Learning",
            "Отчёты",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**ИСТОЧНИК ДАННЫХ**")
    dataset_choice = st.radio(
        "Выберите источник",
        ["Демонстрационные данные", "Загрузить файл"],
        index=(
            0 if st.session_state.active_dataset == "Демонстрационные данные" else 1
        ),
    )
    if dataset_choice == "Загрузить файл":
        uploaded_file = st.file_uploader(
            "CSV или Excel",
            type=["csv", "xlsx", "xls"],
            help="Файл обрабатывается в текущем сеансе приложения.",
        )
        if uploaded_file is not None:
            try:
                st.session_state.uploaded_data = load_uploaded_data(uploaded_file)
                st.session_state.uploaded_name = uploaded_file.name
                st.session_state.active_dataset = "Загруженный файл"
            except Exception as error:
                st.error(f"Ошибка загрузки: {error}")
        if st.session_state.uploaded_data is None:
            st.info("Загрузите файл для начала анализа.")
    else:
        st.session_state.active_dataset = "Демонстрационные данные"
    st.divider()
    st.markdown(
        f'<span style="color:{C["green"]}">●</span> '
        '<span style="color:#A6B5CC">Интерфейс активен</span>',
        unsafe_allow_html=True,
    )
    st.caption("NOVA ANALYTICS · 2.0")
try:
    if (
        st.session_state.active_dataset == "Загруженный файл"
        and st.session_state.uploaded_data is not None
    ):
        raw_data = st.session_state.uploaded_data.copy()
        dataset_name = st.session_state.uploaded_name or "Загруженный файл"
    else:
        raw_data = get_demo_data().copy()
        dataset_name = "Демонстрационный набор"
    data = prepare_data(raw_data)
except Exception as error:
    st.error(f"Не удалось загрузить данные: {error}")
    st.stop()
required_columns = {"quantity", "unit_price", "revenue"}
if not required_columns.issubset(data.columns):
    st.error(
        "Для анализа продаж необходимы столбцы quantity и unit_price. "
        "Проверьте структуру файла."
    )
    st.stop()
st.markdown(
    '<div class="nova-eyebrow">ИНТЕЛЛЕКТУАЛЬНАЯ ПЛАТФОРМА АНАЛИТИКИ</div>',
    unsafe_allow_html=True,
)
st.title("NOVA ANALYTICS")
st.markdown(
    '<div class="nova-subtitle">'
    "Интеллектуальная система анализа и обработки данных"
    "</div>",
    unsafe_allow_html=True,
)
st.caption(f"Текущий источник: {dataset_name}")
st.divider()
if page == "Обзор":
    section_header(
        "Обзор бизнеса",
        "Ключевые показатели и состояние текущего набора данных.",
    )
    total_revenue = data["revenue"].sum()
    total_records = len(data)
    total_quantity = data["quantity"].sum()
    average_revenue = data["revenue"].mean()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Общая выручка",
        format_number(total_revenue),
        help="Сумма выручки по всем записям.",
    )
    k2.metric(
        "Записи о продажах",
        format_number(total_records),
        help="Количество строк в текущем наборе данных.",
    )
    k3.metric(
        "Продано единиц",
        format_number(total_quantity),
        help="Общее количество проданных товаров.",
    )
    k4.metric(
        "Выручка на одну запись",
        format_number(average_revenue),
        help="Средняя выручка на одну запись.",
    )
    st.divider()
    left, right = st.columns([1.65, 1])
    with left:
        section_header(
            "Динамика выручки",
            "Изменение выручки по датам.",
        )
        dated = (
            data.dropna(subset=["date"]).copy() if "date" in data else pd.DataFrame()
        )
        if not dated.empty:
            trend = (
                dated.groupby("date", as_index=False)["revenue"]
                .sum()
                .sort_values("date")
            )
            fig = px.area(
                trend,
                x="date",
                y="revenue",
                labels={
                    "date": "Дата",
                    "revenue": "Выручка",
                },
            )
            fig.update_traces(
                line=dict(color=C["cyan"], width=3),
                fillcolor="rgba(66,214,208,0.12)",
                hovertemplate=(
                    "Дата: %{x|%d.%m.%Y}<br>" "Выручка: %{y:,.0f}<extra></extra>"
                ),
            )
            st.plotly_chart(
                style_chart(fig),
                use_container_width=True,
            )
        else:
            st.info("Для этого набора нет корректных дат.")
    with right:
        section_header(
            "Структура выручки",
            "Доля каждой товарной категории.",
        )
        if "category" in data.columns:
            category = data.groupby("category", as_index=False)["revenue"].sum()
            category["category"] = category["category"].replace(VALUE_TRANSLATION)
            fig = px.pie(
                category,
                names="category",
                values="revenue",
                hole=0.68,
                color_discrete_sequence=[C["blue"], C["cyan"], "#A78BFA"],
            )
            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                hovertemplate=("%{label}<br>Выручка: %{value:,.0f}<extra></extra>"),
            )
            st.plotly_chart(
                style_chart(fig),
                use_container_width=True,
            )
        else:
            st.info("В наборе нет столбца категорий.")
    st.divider()
    section_header(
        "Краткие бизнес-наблюдения",
        "Автоматические выводы на основе фактических значений.",
    )
    insight1, insight2, insight3 = st.columns(3)
    if "category" in data.columns:
        category_totals = data.groupby("category")["revenue"].sum()
        best_category = category_totals.idxmax()
        best_category_value = category_totals.max()
        best_category_name = VALUE_TRANSLATION.get(best_category, best_category)
    else:
        best_category_name = "Не определено"
        best_category_value = None
    if "city" in data.columns:
        city_totals = data.groupby("city")["revenue"].sum()
        best_city = city_totals.idxmax()
        best_city_name = VALUE_TRANSLATION.get(best_city, best_city)
    else:
        best_city_name = "Не определено"
    with insight1:
        st.markdown('<div class="nova-panel">', unsafe_allow_html=True)
        st.markdown("**Лидирующая категория**")
        st.markdown(
            f'<div class="nova-highlight">{best_category_name}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Выручка: {format_number(best_category_value)}"
            if best_category_value is not None
            else "Нет данных"
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with insight2:
        st.markdown('<div class="nova-panel">', unsafe_allow_html=True)
        st.markdown("**Лидирующий город**")
        st.markdown(
            f'<div class="nova-highlight">{best_city_name}</div>',
            unsafe_allow_html=True,
        )
        st.caption("По суммарной выручке")
        st.markdown("</div>", unsafe_allow_html=True)
    with insight3:
        st.markdown('<div class="nova-panel">', unsafe_allow_html=True)
        st.markdown("**Качество данных**")
        missing_count = int(data.isna().sum().sum())
        duplicate_count = int(data.duplicated().sum())
        st.markdown(
            f'<div class="nova-highlight">{missing_count} пропусков</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Дубликатов строк: {duplicate_count}")
        st.markdown("</div>", unsafe_allow_html=True)
    st.divider()
    section_header("Последние записи")
    st.dataframe(
        translate_table(data.tail(8)),
        use_container_width=True,
        hide_index=True,
    )
elif page == "Аналитика":
    section_header(
        "Расширенная аналитика",
        "Исследуйте продажи с помощью интерактивных фильтров.",
    )
    filtered = data.copy()
    f1, f2, f3 = st.columns(3)
    if "city" in filtered.columns:
        cities = sorted(filtered["city"].dropna().unique())
        with f1:
            selected_cities = st.multiselect(
                "Города",
                cities,
                default=cities,
                format_func=lambda x: VALUE_TRANSLATION.get(x, x),
            )
        filtered = filtered[filtered["city"].isin(selected_cities)]
    if "category" in filtered.columns:
        categories = sorted(filtered["category"].dropna().unique())
        with f2:
            selected_categories = st.multiselect(
                "Категории",
                categories,
                default=categories,
                format_func=lambda x: VALUE_TRANSLATION.get(x, x),
            )
        filtered = filtered[filtered["category"].isin(selected_categories)]
    if "product" in filtered.columns:
        products = sorted(filtered["product"].dropna().unique())
        with f3:
            selected_products = st.multiselect(
                "Товары",
                products,
                default=products,
                format_func=lambda x: VALUE_TRANSLATION.get(x, x),
            )
        filtered = filtered[filtered["product"].isin(selected_products)]
    if "date" in filtered.columns:
        valid_dates = filtered["date"].dropna()
        if not valid_dates.empty:
            start_date = valid_dates.min().date()
            end_date = valid_dates.max().date()
            selected_range = st.date_input(
                "Период анализа",
                value=(start_date, end_date),
            )
            if isinstance(selected_range, tuple) and len(selected_range) == 2:
                start, end = selected_range
                filtered = filtered[filtered["date"].dt.date.between(start, end)]
    st.divider()
    if filtered.empty:
        st.warning("По заданным параметрам данные не найдены.")
    else:
        a, b, c = st.columns(3)
        a.metric("Выручка", format_number(filtered["revenue"].sum()))
        b.metric("Записи", format_number(len(filtered)))
        c.metric(
            "Выручка на одну запись",
            format_number(filtered["revenue"].mean()),
        )
        left, right = st.columns(2)
        with left:
            section_header("Выручка по категориям")
            if "category" in filtered.columns:
                summary = filtered.groupby("category", as_index=False)["revenue"].sum()
                summary["category"] = summary["category"].replace(VALUE_TRANSLATION)
                fig = px.bar(
                    summary,
                    x="category",
                    y="revenue",
                    color="category",
                    color_discrete_sequence=[C["blue"], C["cyan"]],
                    labels={
                        "category": "Категория",
                        "revenue": "Выручка",
                    },
                )
                fig.update_traces(
                    texttemplate="%{y:,.0f}",
                    textposition="outside",
                    textfont=dict(color=C["text"], size=12),
                    cliponaxis=False,
                    hovertemplate=(
                        "Категория: %{x}<br>" "Выручка: %{y:,.0f}<extra></extra>"
                    ),
                )
                fig.update_yaxes(tickformat=",.0f", rangemode="tozero")
                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True,
                )
        with right:
            section_header("Выручка по городам")
            if "city" in filtered.columns:
                summary = (
                    filtered.groupby("city", as_index=False)["revenue"]
                    .sum()
                    .sort_values("revenue", ascending=False)
                )
                summary["city"] = summary["city"].replace(VALUE_TRANSLATION)
                fig = px.bar(
                    summary,
                    x="city",
                    y="revenue",
                    color_discrete_sequence=[C["cyan"]],
                    labels={
                        "city": "Город",
                        "revenue": "Выручка",
                    },
                )
                fig.update_traces(
                    texttemplate="%{y:,.0f}",
                    textposition="outside",
                    textfont=dict(color=C["text"], size=12),
                    cliponaxis=False,
                    hovertemplate=(
                        "Город: %{x}<br>" "Выручка: %{y:,.0f}<extra></extra>"
                    ),
                )
                fig.update_yaxes(tickformat=",.0f", rangemode="tozero")
                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True,
                )
        section_header("Детализация по товарам")
        if "product" in filtered.columns:
            products_summary = (
                filtered.groupby("product", as_index=False)
                .agg(
                    Выручка=("revenue", "sum"),
                    Количество=("quantity", "sum"),
                    Средняя_цена=("unit_price", "mean"),
                )
                .sort_values("Выручка", ascending=False)
            )
            products_summary["product"] = products_summary["product"].replace(
                VALUE_TRANSLATION
            )
            products_summary = products_summary.rename(columns={"product": "Товар"})
            products_summary = products_summary.rename(
                columns={"Средняя_цена": "Средняя цена"}
            )
            products_table = (
                products_summary.style.format(
                    {
                        "Выручка": lambda value: format_number(value),
                        "Количество": lambda value: format_number(value),
                        "Средняя цена": lambda value: (
                            f"{value:,.2f}".replace(",", " ")
                        ),
                    }
                )
                .set_properties(
                    **{
                        "background-color": C["panel"],
                        "color": C["text"],
                        "border-color": C["border"],
                        "padding": "12px 14px",
                    }
                )
                .set_table_styles(
                    [
                        {
                            "selector": "th",
                            "props": [
                                ("background-color", C["panel2"]),
                                ("color", C["cyan"]),
                                ("font-weight", "700"),
                                ("border-color", C["border"]),
                                ("padding", "13px 14px"),
                            ],
                        },
                        {
                            "selector": "td",
                            "props": [
                                ("border-color", C["border"]),
                                ("font-size", "0.92rem"),
                            ],
                        },
                    ]
                )
            )
            st.dataframe(
                products_table,
                use_container_width=True,
                hide_index=True,
            )
elif page == "Data Studio":
    section_header(
        "Data Studio",
        "Просмотр, импорт и подготовка данных для анализа.",
    )
    tab1, tab2 = st.tabs(["Предпросмотр", "Информация о наборе"])
    with tab1:
        st.caption(f"{len(data):,} записей · {len(data.columns)} столбцов")
    search = st.text_input(
        "Поиск по таблице",
        placeholder="Введите товар, город, категорию или значение...",
        key="data_studio_search",
    )
    display_data = translate_table(data.copy())
    if search.strip():
        search_value = search.strip()
        mask = display_data.apply(
            lambda column: column.astype(str).str.contains(
                search_value,
                case=False,
                regex=False,
                na=False,
            )
        ).any(axis=1)
        display_data = display_data.loc[mask]
        st.caption(f"Найдено записей: {len(display_data)} из {len(data)}")
    else:
        st.caption(f"Всего записей: {len(data)}")
    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True,
    )
    csv_bytes = translate_table(data).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Экспортировать данные в CSV",
        data=csv_bytes,
        file_name="NOVA_ANALYTICS_Data.csv",
        mime="text/csv",
    )
    with tab2:
        info = pd.DataFrame(
            {
                "Столбец": [
                    COLUMN_TRANSLATION.get(column, column) for column in data.columns
                ],
                "Тип данных": [
                    (
                        "Дата и время"
                        if pd.api.types.is_datetime64_any_dtype(data[column])
                        else (
                            "Логический тип"
                            if pd.api.types.is_bool_dtype(data[column])
                            else (
                                "Целое число"
                                if pd.api.types.is_integer_dtype(data[column])
                                else (
                                    "Число"
                                    if pd.api.types.is_numeric_dtype(data[column])
                                    else "Текст"
                                )
                            )
                        )
                    )
                    for column in data.columns
                ],
                "Пропуски": data.isna().sum().values,
                "Уникальные значения": [
                    data[column].nunique() for column in data.columns
                ],
            }
        )
        st.dataframe(
            info,
            use_container_width=True,
            hide_index=True,
        )
elif page == "Качество данных":
    section_header(
        "Контроль качества данных",
        "Проверка полноты, целостности и структуры набора.",
    )
    missing_total = int(data.isna().sum().sum())
    duplicate_total = int(data.duplicated().sum())
    total_cells = int(data.size)
    completeness = 100 * (1 - missing_total / total_cells) if total_cells else 0
    q1, q2, q3 = st.columns(3)
    q1.metric("Заполненность", f"{completeness:.1f}%")
    q2.metric("Пропущенные значения", missing_total)
    q3.metric("Дубликаты строк", duplicate_total)
    st.divider()
    section_header(
        "Пропуски по столбцам",
        "Количество незаполненных ячеек в каждом поле.",
    )
    if missing_total == 0:
        st.success("Пропущенные значения не обнаружены — все столбцы заполнены.")
    else:
        missing = data.isna().sum().reset_index()
        missing.columns = ["column", "missing"]
        missing["column"] = missing["column"].replace(COLUMN_TRANSLATION)
        missing = missing[missing["missing"] > 0]

        fig = px.bar(
            missing,
            x="column",
            y="missing",
            color="missing",
            color_continuous_scale=["#42D6D0", "#6385FF"],
            labels={
                "column": "Столбец",
                "missing": "Пропуски",
            },
            text="missing",
        )
        fig.update_traces(textposition="outside")

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
        )
    st.divider()
    section_header("Структура данных")
    structure = pd.DataFrame(
        {
            "Столбец": [
                COLUMN_TRANSLATION.get(column, column) for column in data.columns
            ],
            "Тип": [
                (
                    "Дата и время"
                    if pd.api.types.is_datetime64_any_dtype(data[column])
                    else (
                        "Логический тип"
                        if pd.api.types.is_bool_dtype(data[column])
                        else (
                            "Целое число"
                            if pd.api.types.is_integer_dtype(data[column])
                            else (
                                "Число"
                                if pd.api.types.is_numeric_dtype(data[column])
                                else "Текст"
                            )
                        )
                    )
                )
                for column in data.columns
            ],
            "Пропуски": data.isna().sum().values,
            "Уникальные значения": [data[column].nunique() for column in data.columns],
        }
    )
    st.dataframe(
        structure,
        use_container_width=True,
        hide_index=True,
    )
    if missing_total == 0 and duplicate_total == 0:
        st.success("В текущем наборе не обнаружены пропуски и полные дубликаты.")
    else:
        st.warning(
            "Обнаружены проблемы качества. Перед анализом рекомендуется "
            "проверить и очистить данные."
        )
elif page == "Machine Learning":
    section_header(
        "Machine Learning Lab",
        "Обучение моделей, оценка качества и визуализация прогнозов.",
    )
    st.markdown("### Конфигурация обучения")
    col1, col2 = st.columns([1, 1])
    with col1:
        test_size_percent = st.slider(
            "Размер тестовой выборки",
            min_value=15,
            max_value=40,
            value=25,
            step=5,
            format="%d%%",
        )
    test_size = test_size_percent / 100
    with col2:
        random_state = st.number_input(
            "Random state",
            min_value=1,
            max_value=9999,
            value=42,
            step=1,
        )
    st.caption(
        "Тестовая выборка используется для оценки моделей "
        "на данных, которые не участвовали в обучении."
    )
    st.markdown("### Запуск моделей")
    run_regression = st.checkbox(
        "Обучить модель регрессии",
        value=True,
    )
    run_classification = st.checkbox(
        "Обучить модель классификации",
        value=True,
    )
    if st.button(
        "Запустить обучение",
        type="primary",
        use_container_width=True,
    ):
        regression_result = None
        classification_result = None
        progress = st.progress(0)
        status = st.empty()
        try:
            if run_regression:
                status.info("Обучение модели регрессии...")
                regression_result = train_regression_model(
                    data,
                    test_size=test_size,
                    random_state=int(random_state),
                )
                progress.progress(50)
            if run_classification:
                status.info("Обучение модели классификации...")
                classification_result = train_classification_model(
                    data,
                    test_size=test_size,
                    random_state=int(random_state),
                )
                progress.progress(100)
            st.session_state["ml_regression"] = regression_result
            st.session_state["ml_classification"] = classification_result
            status.success("Обучение завершено успешно.")
        except Exception as error:
            status.error(f"Ошибка обучения: {error}")
    regression_result = st.session_state.get("ml_regression")
    classification_result = st.session_state.get("ml_classification")
    if regression_result or classification_result:
        st.divider()
        st.markdown("### Результаты моделей")
        if regression_result:
            st.markdown("#### Регрессионная модель")
            metrics = regression_result["metrics"]
            metric_columns = st.columns(3)
            metric_columns[0].metric(
                "MAE",
                f"{metrics['MAE']:,.2f}",
            )
            metric_columns[1].metric(
                "RMSE",
                f"{metrics['RMSE']:,.2f}",
            )
            metric_columns[2].metric(
                "R²",
                f"{metrics['R2']:.3f}",
            )
            regression_chart = pd.DataFrame(
                {
                    "Фактическая выручка": regression_result["y_test"].to_numpy(),
                    "Прогноз выручки": regression_result["predictions"],
                }
            )
            fig = px.scatter(
                regression_chart,
                x="Фактическая выручка",
                y="Прогноз выручки",
                title="Фактические значения и прогноз модели",
                template="plotly_dark",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "MAE и RMSE показывают среднюю величину ошибки. "
                "R² оценивает, насколько модель объясняет изменчивость "
                "целевого показателя."
            )
        if classification_result:
            st.divider()
            st.markdown("#### Классификационная модель")

            metrics = classification_result["metrics"]
            metric_columns = st.columns(5)

            for column, (name, value) in zip(
                metric_columns,
                metrics.items(),
            ):
                column.metric(name, f"{value:.3f}")

            st.markdown(
                "##### \u0420\u0430\u0441\u0448\u0438\u0444\u0440\u043e\u0432\u043a\u0430 \u043c\u0435\u0442\u0440\u0438\u043a"
            )

            metric_descriptions = [
                (
                    "Accuracy",
                    "\u041e\u0431\u0449\u0430\u044f \u0442\u043e\u0447\u043d\u043e\u0441\u0442\u044c \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432.",
                ),
                (
                    "Precision",
                    "\u0422\u043e\u0447\u043d\u043e\u0441\u0442\u044c \u043f\u043e\u043b\u043e\u0436\u0438\u0442\u0435\u043b\u044c\u043d\u044b\u0445 \u043f\u0440\u043e\u0433\u043d\u043e\u0437\u043e\u0432.",
                ),
                (
                    "Recall",
                    "\u041f\u043e\u043b\u043d\u043e\u0442\u0430 \u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0435\u043d\u0438\u044f \u043f\u043e\u043b\u043e\u0436\u0438\u0442\u0435\u043b\u044c\u043d\u043e\u0433\u043e \u043a\u043b\u0430\u0441\u0441\u0430.",
                ),
                (
                    "F1-score",
                    "\u0411\u0430\u043b\u0430\u043d\u0441 Precision \u0438 Recall.",
                ),
                (
                    "ROC-AUC",
                    "\u0421\u043f\u043e\u0441\u043e\u0431\u043d\u043e\u0441\u0442\u044c \u0440\u0430\u0437\u043b\u0438\u0447\u0430\u0442\u044c \u043a\u043b\u0430\u0441\u0441\u044b.",
                ),
            ]

            description_columns = st.columns(2)

            for index, (name, description) in enumerate(metric_descriptions):
                with description_columns[index % 2]:
                    st.markdown(
                        f"""
                        <div class="nova-panel" style="padding: 12px 15px; margin-bottom: 10px;">
                            <div style="font-weight: 700; color: #42D6D0;">
                                {name}
                            </div>
                            <div style="font-size: 13px; color: #A6B5CC; margin-top: 5px;">
                                {description}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown(
                "##### \u041c\u0430\u0442\u0440\u0438\u0446\u0430 \u043e\u0448\u0438\u0431\u043e\u043a"
            )

            class_labels = classification_result["class_labels"]
            matrix = classification_result["confusion_matrix"]

            class_names = {
                "Electronics": "\u042d\u043b\u0435\u043a\u0442\u0440\u043e\u043d\u0438\u043a\u0430",
                "Furniture": "\u041c\u0435\u0431\u0435\u043b\u044c",
            }
            display_labels = [class_names.get(label, label) for label in class_labels]

            confusion_chart = px.imshow(
                matrix,
                x=display_labels,
                y=display_labels,
                text_auto=True,
                aspect="auto",
                color_continuous_scale=["#162640", "#42D6D0"],
                labels={
                    "x": "\u041f\u0440\u0435\u0434\u0441\u043a\u0430\u0437\u0430\u043d\u043d\u044b\u0439 \u043a\u043b\u0430\u0441\u0441",
                    "y": "\u0424\u0430\u043a\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0439 \u043a\u043b\u0430\u0441\u0441",
                    "color": "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e",
                },
                title="\u0421\u0440\u0430\u0432\u043d\u0435\u043d\u0438\u0435 \u0444\u0430\u043a\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0445 \u0438 \u043f\u0440\u0435\u0434\u0441\u043a\u0430\u0437\u0430\u043d\u043d\u044b\u0445 \u043a\u043b\u0430\u0441\u0441\u043e\u0432",
            )

            confusion_chart.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#F1F5FC",
                title_font_color="#F1F5FC",
            )

            st.plotly_chart(
                confusion_chart,
                use_container_width=True,
            )

            st.markdown(
                "##### \u0421\u0440\u0430\u0432\u043d\u0435\u043d\u0438\u0435 \u043a\u043b\u0430\u0441\u0441\u043e\u0432"
            )

            actual_values = classification_result["y_test"].map(
                lambda value: class_names.get(value, value)
            )
            predicted_values = [
                class_names.get(value, value)
                for value in classification_result["predictions"]
            ]

            classification_chart = pd.DataFrame(
                {
                    "\u0424\u0430\u043a\u0442\u0438\u0447\u0435\u0441\u043a\u0430\u044f \u043a\u0430\u0442\u0435\u0433\u043e\u0440\u0438\u044f": actual_values.to_numpy(),
                    "\u041f\u0440\u0435\u0434\u0441\u043a\u0430\u0437\u0430\u043d\u043d\u0430\u044f \u043a\u0430\u0442\u0435\u0433\u043e\u0440\u0438\u044f": predicted_values,
                }
            )

            st.dataframe(
                classification_chart,
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "\u041c\u0435\u0442\u0440\u0438\u043a\u0438 \u0440\u0430\u0441\u0441\u0447\u0438\u0442\u0430\u043d\u044b \u043d\u0430 \u0442\u0435\u0441\u0442\u043e\u0432\u043e\u0439 \u0432\u044b\u0431\u043e\u0440\u043a\u0435. "
                "\u0418\u0437-\u0437\u0430 \u043d\u0435\u0431\u043e\u043b\u044c\u0448\u043e\u0433\u043e \u043e\u0431\u044a\u0451\u043c\u0430 \u0434\u0435\u043c\u043e\u043d\u0441\u0442\u0440\u0430\u0446\u0438\u043e\u043d\u043d\u044b\u0445 \u0434\u0430\u043d\u043d\u044b\u0445 "
                "\u0440\u0435\u0437\u0443\u043b\u044c\u0442\u0430\u0442\u044b \u043d\u0435 \u044f\u0432\u043b\u044f\u044e\u0442\u0441\u044f \u043e\u043a\u043e\u043d\u0447\u0430\u0442\u0435\u043b\u044c\u043d\u043e\u0439 \u043e\u0446\u0435\u043d\u043a\u043e\u0439 "
                "\u043a\u0430\u0447\u0435\u0441\u0442\u0432\u0430 \u043c\u043e\u0434\u0435\u043b\u0438."
            )

    else:
        st.info(
            "Выберите модели и нажмите «Запустить обучение», "
            "чтобы увидеть результаты."
        )
elif page == "Отчёты":
    section_header(
        "Report Center",
        "Формирование и распространение аналитических документов.",
    )
    if st.button(
        "СФОРМИРОВАТЬ НОВЫЕ ОТЧЁТЫ",
        use_container_width=True,
    ):
        try:
            with st.spinner("Выполняется аналитический конвейер..."):
                from main import setup_logging, run_pipeline

                setup_logging()
                run_pipeline()
            st.success("Формирование отчётов завершено.")
            st.rerun()
        except Exception as error:
            st.error(f"Ошибка формирования: {error}")
    excel_path = REPORTS_DIR / "nova_analytics_report.xlsx"
    pdf_path = REPORTS_DIR / "nova_analytics_report.pdf"
    r1, r2 = st.columns(2)
    with r1:
        st.markdown('<div class="nova-panel">', unsafe_allow_html=True)
        st.markdown("#### Excel")
        st.caption("Таблицы и аналитические показатели.")
        if excel_path.exists():
            st.success("Файл готов к скачиванию")
            st.download_button(
                "Скачать Excel",
                data=excel_path.read_bytes(),
                file_name="NOVA_ANALYTICS_Report.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
                use_container_width=True,
            )
        else:
            st.info("Отчёт ещё не сформирован.")
        st.markdown("</div>", unsafe_allow_html=True)
    with r2:
        st.markdown('<div class="nova-panel">', unsafe_allow_html=True)
        st.markdown("#### PDF")
        st.caption("Форматированный аналитический документ.")
        if pdf_path.exists():
            st.success("Файл готов к скачиванию")
            st.download_button(
                "Скачать PDF",
                data=pdf_path.read_bytes(),
                file_name="NOVA_ANALYTICS_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.info("Отчёт ещё не сформирован.")
        st.markdown("</div>", unsafe_allow_html=True)
    st.divider()
    section_header(
        "Отправка по электронной почте",
        "Передача сформированных документов получателю.",
    )
    recipient = st.text_input(
        "Адрес получателя",
        placeholder="example@gmail.com",
    )
    if st.button(
        "ОТПРАВИТЬ ОТЧЁТЫ",
        use_container_width=True,
    ):
        if not recipient or "@" not in recipient:
            st.error("Введите корректный адрес электронной почты.")
        elif not pdf_path.exists() or not excel_path.exists():
            st.error("Сначала сформируйте оба отчёта.")
        else:
            try:
                with st.spinner("Передача письма почтовому серверу..."):
                    send_email_report(
                        recipient=recipient,
                        attachments=[pdf_path, excel_path],
                    )
                st.success(
                    "Письмо передано почтовому серверу. "
                    "Фактическую доставку следует проверить в почте."
                )
            except Exception as error:
                import logging

                logging.exception("Dashboard email delivery failed.")

                st.error(
                    f"Не удалось отправить письмо: " f"{type(error).__name__}: {error}"
                )
st.markdown(
    """
    <div class="nova-footer">
        NOVA ANALYTICS · ПЛАТФОРМА АНАЛИТИКИ<br>
        Интеллектуальная обработка данных · 2026
    </div>
    """,
    unsafe_allow_html=True,
)
