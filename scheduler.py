import argparse
import logging
import re
import time

import schedule

from main import run_pipeline, setup_logging

logger = logging.getLogger("nova_scheduler")


def scheduled_pipeline():
    """Запускает конвейер обработки данных по расписанию."""

    logger.info("Плановый запуск NOVA ANALYTICS.")

    try:
        run_pipeline()
        logger.info("Плановый запуск завершён успешно.")

    except Exception:
        logger.exception("Ошибка планового запуска.")


def validate_run_time(run_time: str) -> bool:
    """Проверяет формат времени HH:MM."""

    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", run_time):
        raise ValueError("Неверный формат времени. Используйте HH:MM, например 09:00.")

    return True


def start_scheduler(run_time: str = "09:00"):
    """Запускает ежедневное выполнение конвейера."""

    validate_run_time(run_time)
    setup_logging()

    schedule.clear()
    schedule.every().day.at(run_time).do(scheduled_pipeline)

    logger.info(
        "Планировщик запущен. Ежедневное выполнение: %s",
        run_time,
    )

    try:
        while True:
            try:
                schedule.run_pending()
            except Exception:
                logger.exception("Непредвиденная ошибка планировщика.")

            time.sleep(1)

    except KeyboardInterrupt:
        logger.info("Работа планировщика остановлена.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Планировщик NOVA ANALYTICS")

    parser.add_argument(
        "--time",
        default="09:00",
        help="Ежедневное время запуска в формате HH:MM",
    )

    args = parser.parse_args()
    start_scheduler(args.time)
