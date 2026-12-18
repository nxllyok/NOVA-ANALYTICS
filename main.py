import logging
import sys
from pathlib import Path

import pandas as pd

from src.data_loader import load_csv
from src.data_processing import clean_data, validate_data
from src.data_analysis import calculate_descriptive_statistics
from src.database import save_analysis_results, save_model
from src.machine_learning import (
    train_regression_model,
    train_classification_model,
)
from src.visualization import (
    save_revenue_trend,
    save_category_chart,
    save_prediction_chart,
)
from src.reporting import export_excel_report, export_pdf_report
from src.email_report import send_email_report

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sales_data.csv"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

logger = logging.getLogger(__name__)


def setup_logging():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                LOGS_DIR / "nova_analytics.log",
                encoding="utf-8",
            ),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def run_pipeline():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 55)
    logger.info("ЗАПУСК NOVA ANALYTICS")
    logger.info("=" * 55)

    raw_data = load_csv(DATA_PATH)
    logger.info("Загружено записей: %s", len(raw_data))

    validation = validate_data(raw_data)
    logger.info("Результат проверки: %s", validation)

    cleaned_data = clean_data(raw_data)
    logger.info("После очистки: %s записей", len(cleaned_data))

    statistics = calculate_descriptive_statistics(cleaned_data)

    cleaned_data["revenue"] = cleaned_data["quantity"] * cleaned_data["unit_price"]

    analysis_results = pd.DataFrame(
        [
            {
                "metric_name": "total_revenue",
                "metric_value": float(cleaned_data["revenue"].sum()),
                "description": "Общая выручка",
            },
            {
                "metric_name": "average_quantity",
                "metric_value": float(cleaned_data["quantity"].mean()),
                "description": "Среднее количество проданных товаров",
            },
            {
                "metric_name": "total_records",
                "metric_value": float(len(cleaned_data)),
                "description": "Количество обработанных записей",
            },
        ]
    )

    saved_count = save_analysis_results(analysis_results)

    logger.info(
        "В PostgreSQL сохранено показателей: %s",
        saved_count,
    )

    regression = train_regression_model(cleaned_data)
    classification = train_classification_model(cleaned_data)

    regression_model = regression.get("model")
    classification_model = classification.get("model")

    if regression_model is None or classification_model is None:
        raise KeyError(
            "Функции обучения должны возвращать обученную модель "
            "в поле 'model'. Проверьте src/machine_learning.py."
        )

    regression_model_id = save_model(
        model=regression_model,
        model_name="NOVA Regression Model",
        model_type="regression",
        metrics=regression["metrics"],
    )

    classification_model_id = save_model(
        model=classification_model,
        model_name="NOVA Classification Model",
        model_type="classification",
        metrics=classification["metrics"],
    )

    logger.info(
        "Модели сохранены в PostgreSQL. " "Regression ID: %s, Classification ID: %s",
        regression_model_id,
        classification_model_id,
    )

    all_metrics = {
        **{
            f"Регрессия | {name}": value
            for name, value in regression["metrics"].items()
        },
        **{
            f"Классификация | {name}": value
            for name, value in classification["metrics"].items()
        },
    }

    trend_chart = save_revenue_trend(
        cleaned_data,
        str(REPORTS_DIR / "revenue_trend.png"),
    )

    category_chart = save_category_chart(
        cleaned_data,
        str(REPORTS_DIR / "category_sales.png"),
    )

    prediction_chart = save_prediction_chart(
        regression["y_test"],
        regression["predictions"],
        str(REPORTS_DIR / "model_predictions.png"),
    )

    chart_paths = [
        str(trend_chart),
        str(category_chart),
        str(prediction_chart),
    ]

    excel_path = export_excel_report(
        data=cleaned_data,
        statistics=statistics,
        metrics=all_metrics,
        output_path=str(REPORTS_DIR / "nova_analytics_report.xlsx"),
    )

    pdf_path = export_pdf_report(
        data=cleaned_data,
        statistics=statistics,
        metrics=all_metrics,
        chart_paths=chart_paths,
        output_path=str(REPORTS_DIR / "nova_analytics_report.pdf"),
    )

    logger.info("ОБРАБОТКА УСПЕШНО ЗАВЕРШЕНА")
    logger.info("Excel: %s", excel_path)
    logger.info("PDF: %s", pdf_path)
    logger.info("Регрессия: %s", regression["metrics"])
    logger.info("Классификация: %s", classification["metrics"])

    return {
        "validation": validation,
        "statistics": statistics,
        "metrics": all_metrics,
        "regression_model_id": regression_model_id,
        "classification_model_id": classification_model_id,
        "excel_path": excel_path,
        "pdf_path": pdf_path,
        "charts": chart_paths,
    }


def email_generated_reports(recipient: str):
    attachments = [
        REPORTS_DIR / "nova_analytics_report.pdf",
        REPORTS_DIR / "nova_analytics_report.xlsx",
    ]

    return send_email_report(
        recipient=recipient,
        attachments=attachments,
    )


if __name__ == "__main__":
    setup_logging()

    try:
        run_pipeline()
    except Exception:
        logger.exception("Ошибка выполнения NOVA ANALYTICS")
        raise
