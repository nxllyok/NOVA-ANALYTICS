import logging
from pathlib import Path

import pandas as pd

from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)

logger = logging.getLogger(__name__)

NAVY = "101B35"
BLUE = "4263EB"
CYAN = "35C2CF"
LIGHT = "F3F6FC"
WHITE = "FFFFFF"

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

STATISTIC_TRANSLATION = {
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

METRIC_TRANSLATION = {
    "MAE": "Средняя абсолютная ошибка",
    "RMSE": "Среднеквадратичная ошибка",
    "R2": "Коэффициент детерминации",
    "Accuracy": "Точность классификации",
    "Precision": "Точность положительного прогноза",
    "Recall": "Полнота",
    "F1": "F1-мера",
    "F1-score": "F1-мера",
    "ROC-AUC": "Площадь под ROC-кривой",
}


def translate_metrics(metrics: dict) -> dict:
    translated = {}

    for key, value in metrics.items():
        parts = key.split(" | ")
        metric_name = parts[-1]
        translated_name = METRIC_TRANSLATION.get(
            metric_name,
            metric_name,
        )

        if len(parts) > 1:
            translated_key = " | ".join(parts[:-1] + [translated_name])
        else:
            translated_key = translated_name

        translated[translated_key] = value

    return translated


def export_excel_report(
    data: pd.DataFrame,
    statistics: pd.DataFrame,
    metrics: dict | None = None,
    output_path: str = "reports/nova_analytics_report.xlsx",
) -> Path:

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    metrics = metrics or {}

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        russian_data = data.rename(columns=COLUMN_TRANSLATION).replace(
            VALUE_TRANSLATION
        )

        russian_data.to_excel(
            writer,
            sheet_name="Данные",
            index=False,
        )

        translated_statistics = statistics.rename(index=STATISTIC_TRANSLATION)

        translated_statistics.to_excel(
            writer,
            sheet_name="Статистика",
            index_label="Показатель",
        )

        translated_metrics = translate_metrics(metrics)

        metrics_df = pd.DataFrame(
            list(translated_metrics.items()),
            columns=["Показатель", "Значение"],
        )

        metrics_df.to_excel(
            writer,
            sheet_name="Метрики моделей",
            index=False,
        )

        workbook = writer.book

        for worksheet in workbook.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            worksheet.sheet_view.showGridLines = False

            for cell in worksheet[1]:
                cell.fill = PatternFill(
                    "solid",
                    fgColor=NAVY,
                )
                cell.font = Font(
                    name="Arial",
                    size=10,
                    bold=True,
                    color=WHITE,
                )
                cell.alignment = Alignment(
                    horizontal="center",
                    vertical="center",
                )

            worksheet.row_dimensions[1].height = 30

            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    cell.font = Font(
                        name="Arial",
                        size=10,
                        color=NAVY,
                    )
                    cell.alignment = Alignment(vertical="center")

                    if cell.row % 2 == 0:
                        cell.fill = PatternFill(
                            "solid",
                            fgColor=LIGHT,
                        )

            for column_cells in worksheet.columns:
                max_length = max(len(str(cell.value or "")) for cell in column_cells)

                column_letter = get_column_letter(column_cells[0].column)

                worksheet.column_dimensions[column_letter].width = min(
                    max(max_length + 3, 14),
                    35,
                )

            worksheet.sheet_properties.pageSetUpPr.fitToPage = True

        workbook["Статистика"].freeze_panes = "B2"

        workbook["Метрики моделей"].column_dimensions["A"].width = 38
        workbook["Метрики моделей"].column_dimensions["B"].width = 20

    logger.info(
        "Excel-отчёт сформирован: %s",
        path,
    )

    return path


def export_pdf_report(
    data: pd.DataFrame,
    statistics: pd.DataFrame,
    metrics: dict | None = None,
    chart_paths: list[str] | None = None,
    output_path: str = "reports/nova_analytics_report.pdf",
) -> Path:

    font_path = Path("C:/Windows/Fonts/arial.ttf")

    if not font_path.exists():
        font_path = Path("C:/Windows/Fonts/Arial.ttf")

    if not font_path.exists():
        raise FileNotFoundError("Шрифт Arial не найден.")

    if "ArialCyrillic" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("ArialCyrillic", str(font_path)))

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    metrics = metrics or {}
    chart_paths = chart_paths or []

    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="NovaTitle",
            parent=styles["Title"],
            fontName="ArialCyrillic",
            fontSize=25,
            leading=31,
            textColor=colors.HexColor("#101B35"),
            alignment=TA_CENTER,
            spaceAfter=8 * mm,
        )
    )

    styles.add(
        ParagraphStyle(
            name="NovaSubtitle",
            parent=styles["Normal"],
            fontName="ArialCyrillic",
            fontSize=10,
            leading=15,
            textColor=colors.HexColor("#4263EB"),
            alignment=TA_CENTER,
            spaceAfter=12 * mm,
        )
    )

    styles.add(
        ParagraphStyle(
            name="NovaHeading",
            parent=styles["Heading2"],
            fontName="ArialCyrillic",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#101B35"),
            spaceBefore=8 * mm,
            spaceAfter=4 * mm,
        )
    )

    styles["Normal"].fontName = "ArialCyrillic"
    styles["Heading1"].fontName = "ArialCyrillic"

    story = [
        Spacer(1, 25 * mm),
        Paragraph(
            "NOVA ANALYTICS",
            styles["NovaTitle"],
        ),
        Paragraph(
            "ИНТЕЛЛЕКТУАЛЬНАЯ СИСТЕМА АВТОМАТИЗАЦИИ ОБРАБОТКИ ДАННЫХ",
            styles["NovaSubtitle"],
        ),
        Paragraph(
            "АНАЛИТИЧЕСКИЙ ОТЧЁТ",
            styles["Heading1"],
        ),
        Spacer(1, 8 * mm),
        Paragraph(
            f"Количество записей в наборе данных: {len(data)}",
            styles["Normal"],
        ),
        Paragraph(
            f"Количество аналитических показателей: {len(statistics)}",
            styles["Normal"],
        ),
        Spacer(1, 8 * mm),
        Paragraph(
            "1. Описательная статистика",
            styles["NovaHeading"],
        ),
    ]

    statistics_table = [["Показатель"] + [str(column) for column in statistics.columns]]

    for index, row in statistics.iterrows():
        translated_index = STATISTIC_TRANSLATION.get(
            str(index),
            str(index),
        )

        statistics_table.append(
            [translated_index]
            + [
                (f"{value:.3f}" if isinstance(value, (int, float)) else str(value))
                for value in row
            ]
        )

    table = Table(
        statistics_table,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#101B35"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, -1),
                    "ArialCyrillic",
                ),
                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.HexColor("#DCE3EF"),
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#F3F6FC"),
                    ],
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE",
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
            ]
        )
    )

    story.append(table)

    if metrics:
        story.append(
            Paragraph(
                "2. Метрики машинного обучения",
                styles["NovaHeading"],
            )
        )

        translated_metrics = translate_metrics(metrics)

        metrics_table = [["Метрика", "Значение"]]

        for name, value in translated_metrics.items():
            metrics_table.append(
                [
                    str(name),
                    (f"{value:.4f}" if isinstance(value, (int, float)) else str(value)),
                ]
            )

        metrics_report = Table(
            metrics_table,
            repeatRows=1,
            colWidths=[75 * mm, 55 * mm],
        )

        metrics_report.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#101B35"),
                    ),
                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.white,
                    ),
                    (
                        "FONTNAME",
                        (0, 0),
                        (-1, -1),
                        "ArialCyrillic",
                    ),
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.4,
                        colors.HexColor("#DCE3EF"),
                    ),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [
                            colors.white,
                            colors.HexColor("#F3F6FC"),
                        ],
                    ),
                    (
                        "FONTSIZE",
                        (0, 0),
                        (-1, -1),
                        9,
                    ),
                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        7,
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        7,
                    ),
                ]
            )
        )

        story.append(metrics_report)

    valid_charts = [Path(chart) for chart in chart_paths if Path(chart).is_file()]

    if valid_charts:
        story.append(PageBreak())

        story.append(
            Paragraph(
                "3. Визуальная аналитика",
                styles["NovaHeading"],
            )
        )

        for chart_path in valid_charts:
            story.append(Spacer(1, 5 * mm))
            story.append(
                Image(
                    str(chart_path),
                    width=165 * mm,
                    height=75 * mm,
                    kind="proportional",
                )
            )

    document.build(story)

    logger.info(
        "PDF-отчёт сформирован: %s",
        path,
    )

    return path
