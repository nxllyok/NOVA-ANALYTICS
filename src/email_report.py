"""Email delivery module for NOVA ANALYTICS."""

import logging
import os
import smtplib

from email.message import EmailMessage
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def send_email_report(
    recipient: str,
    attachments: list[str | Path],
) -> bool:
    """Send PDF and Excel reports using Gmail SMTP over SSL."""

    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_path, override=True)

    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "465"))
    smtp_user = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_PASSWORD")
    sender = os.getenv("EMAIL_SENDER") or smtp_user

    if not all([smtp_host, smtp_user, smtp_password, sender]):
        raise ValueError("Missing SMTP settings. Check the .env file.")

    if not recipient or "@" not in recipient:
        raise ValueError("Please provide a valid recipient email address.")

    message = EmailMessage()
    message["Subject"] = "NOVA ANALYTICS — Аналитический отчёт"
    message["From"] = sender
    message["To"] = recipient

    message.set_content(
        "Здравствуйте!\n\n"
        "Во вложении находятся аналитические отчёты NOVA ANALYTICS.\n\n"
        "С уважением,\n"
        "NOVA ANALYTICS"
    )

    for attachment in attachments:
        file_path = Path(attachment)

        if not file_path.is_file():
            raise FileNotFoundError(f"Report file not found: {file_path}")

        extension = file_path.suffix.lower()

        if extension == ".pdf":
            maintype, subtype = "application", "pdf"
        elif extension == ".xlsx":
            maintype = "application"
            subtype = "vnd.openxmlformats-officedocument." "spreadsheetml.sheet"
        else:
            raise ValueError(f"Unsupported attachment format: {extension}")

        with file_path.open("rb") as file:
            message.add_attachment(
                file.read(),
                maintype=maintype,
                subtype=subtype,
                filename=file_path.name,
            )

    try:
        with smtplib.SMTP_SSL(
            smtp_host,
            smtp_port,
            timeout=30,
        ) as server:
            server.login(smtp_user, smtp_password)
            server.send_message(message)

        logger.info("Report successfully sent to %s", recipient)
        return True

    except (smtplib.SMTPException, OSError):
        logger.exception("Email delivery failed.")
        raise
