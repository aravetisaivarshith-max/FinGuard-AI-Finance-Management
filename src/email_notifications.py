from email.message import EmailMessage
import logging
import smtplib
import ssl


logger = logging.getLogger(__name__)


def email_settings_ready(settings):
    required = ("smtp_host", "smtp_username", "smtp_password")
    return all(str(settings.get(key, "")).strip() for key in required)


def send_email_notification(settings, recipient, subject, body):
    if not email_settings_ready(settings):
        return False

    host = str(settings["smtp_host"]).strip()
    username = str(settings["smtp_username"]).strip()
    password = str(settings["smtp_password"]).strip()
    sender = str(settings.get("from_address") or username).strip()
    security = str(settings.get("security", "starttls")).strip().casefold()

    try:
        port = int(settings.get("smtp_port", 587))
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = sender
        message["To"] = recipient
        message.set_content(body)

        if security == "ssl":
            with smtplib.SMTP_SSL(
                host,
                port,
                timeout=20,
                context=ssl.create_default_context(),
            ) as server:
                server.login(username, password)
                server.send_message(message)
        else:
            with smtplib.SMTP(host, port, timeout=20) as server:
                server.ehlo()
                server.starttls(context=ssl.create_default_context())
                server.ehlo()
                server.login(username, password)
                server.send_message(message)
        return True
    except (OSError, smtplib.SMTPException, ValueError) as error:
        logger.warning(
            "SMTP email send failed (%s). Check the provider settings and credentials.",
            type(error).__name__,
        )
        return False
