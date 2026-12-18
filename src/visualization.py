"""Модуль визуализации NOVA ANALYTICS."""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import plotly.express as px

logger = logging.getLogger(__name__)

NAVY = "#101B35"
BLUE = "#4263EB"
CYAN = "#35C2CF"
LIGHT = "#F3F6FC"
WHITE = "#FFFFFF"


def configure_visual_style():
    """Настраивает единый стиль графиков."""

    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=1.0,
    )

    plt.rcParams.update(
        {
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "axes.edgecolor": "#DCE3EF",
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
            "axes.titleweight": "bold",
            "font.family": "DejaVu Sans",
        }
    )


def save_revenue_trend(
    data: pd.DataFrame,
    output_path: str = "reports/revenue_trend.png",
) -> Path:
    """Создаёт график месячной динамики выручки."""

    required = {"date", "quantity", "unit_price"}

    if not required.issubset(data.columns):
        raise ValueError(f"Отсутствуют столбцы: {required - set(data.columns)}")

    prepared = data.copy()
    prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")
    prepared["revenue"] = pd.to_numeric(
        prepared["quantity"], errors="coerce"
    ) * pd.to_numeric(prepared["unit_price"], errors="coerce")

    prepared = prepared.dropna(subset=["date", "revenue"])

    monthly = prepared.set_index("date")["revenue"].resample("ME").sum()

    configure_visual_style()

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        monthly.index,
        monthly.values,
        color=BLUE,
        linewidth=2.8,
        marker="o",
        markersize=6,
    )

    ax.fill_between(
        monthly.index,
        monthly.values,
        color=CYAN,
        alpha=0.15,
    )

    ax.set_title(
        "Динамика выручки по месяцам",
        fontsize=15,
        pad=18,
    )
    ax.set_xlabel("Месяц")
    ax.set_ylabel("Выручка")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    logger.info("График динамики сохранён: %s", path)

    return path


def save_category_chart(
    data: pd.DataFrame,
    output_path: str = "reports/category_sales.png",
) -> Path:
    """Создаёт диаграмму выручки по категориям."""

    required = {"category", "quantity", "unit_price"}

    if not required.issubset(data.columns):
        raise ValueError(f"Отсутствуют столбцы: {required - set(data.columns)}")

    category_translation = {
        "Electronics": "Электроника",
        "Furniture": "Мебель",
    }

    prepared = data.copy()
    prepared["category"] = prepared["category"].replace(category_translation)

    prepared["revenue"] = pd.to_numeric(
        prepared["quantity"], errors="coerce"
    ) * pd.to_numeric(prepared["unit_price"], errors="coerce")

    summary = (
        prepared.dropna(subset=["category", "revenue"])
        .groupby("category")["revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    configure_visual_style()

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        x=summary.index,
        y=summary.values,
        hue=summary.index,
        palette=[BLUE, CYAN],
        legend=False,
        ax=ax,
    )

    ax.set_title(
        "Выручка по категориям товаров",
        fontsize=15,
        pad=18,
    )
    ax.set_xlabel("Категория")
    ax.set_ylabel("Выручка")

    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    logger.info("Диаграмма категорий сохранена: %s", path)

    return path


def save_prediction_chart(
    actual,
    predicted,
    output_path: str = "reports/model_predictions.png",
) -> Path:
    """Сравнивает фактические и прогнозируемые значения."""

    if len(actual) != len(predicted):
        raise ValueError("Количество фактических значений и прогнозов не совпадает.")

    configure_visual_style()

    fig, ax = plt.subplots(figsize=(9, 5))

    positions = range(len(actual))

    ax.plot(
        positions,
        list(actual),
        marker="o",
        linewidth=2,
        color=BLUE,
        label="Фактическая выручка",
    )

    ax.plot(
        positions,
        list(predicted),
        marker="s",
        linewidth=2,
        color=CYAN,
        label="Прогноз модели",
    )

    ax.set_title(
        "Фактическая выручка и прогноз модели",
        fontsize=15,
        pad=18,
    )
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel("Выручка")
    ax.legend()

    fig.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    logger.info("График прогнозов сохранён: %s", path)

    return path


def create_interactive_revenue_chart(
    data: pd.DataFrame,
):
    """Создаёт интерактивный график выручки с помощью Plotly."""

    required = {"date", "quantity", "unit_price"}

    if not required.issubset(data.columns):
        raise ValueError(f"Отсутствуют столбцы: {required - set(data.columns)}")

    prepared = data.copy()
    prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")
    prepared["revenue"] = pd.to_numeric(
        prepared["quantity"], errors="coerce"
    ) * pd.to_numeric(prepared["unit_price"], errors="coerce")

    prepared = prepared.dropna(subset=["date", "revenue"])

    monthly = prepared.set_index("date")["revenue"].resample("ME").sum().reset_index()

    figure = px.line(
        monthly,
        x="date",
        y="revenue",
        markers=True,
        title="Интерактивная динамика выручки",
        labels={
            "date": "Дата",
            "revenue": "Выручка",
        },
        template="plotly_white",
    )

    figure.update_traces(
        line={"color": BLUE, "width": 3},
        marker={"size": 8, "color": CYAN},
    )

    figure.update_layout(
        title_font_color=NAVY,
        font_color=NAVY,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
    )

    return figure
