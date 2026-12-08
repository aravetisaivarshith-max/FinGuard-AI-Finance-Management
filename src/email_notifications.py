from email.message import EmailMessage
import logging
import smtplib
import socket
import ssl


logger = logging.getLogger(__name__)


def email_settings_ready(settings):
    required = ("smtp_host", "smtp_username", "smtp_password")
    return all(str(settings.get(key, "")).strip() for key in required)


def _smtp_failure_message(error):
    """Return a safe, actionable explanation without exposing server replies."""
    if isinstance(error, smtplib.SMTPAuthenticationError):
        return (
            "SMTP login was rejected. Check the SMTP username and password. "
            "For Gmail, use an App Password rather than your normal password."
        )
    if isinstance(error, smtplib.SMTPRecipientsRefused):
        return (
            "The mail server rejected the recipient or sender address. "
            "Check the signed-in address and from_address setting."
        )
    if isinstance(error, smtplib.SMTPNotSupportedError):
        return (
            "The mail server did not accept the selected TLS mode. Use STARTTLS "
            "with port 587, or SSL with port 465, as supported by your provider."
        )
    if isinstance(error, ssl.SSLError):
        return (
            "The secure connection failed. Check that the SMTP port and security "
            "mode match your provider (usually STARTTLS/587 or SSL/465)."
        )
    if isinstance(error, (socket.gaierror, ConnectionError, TimeoutError)):
        return (
            "The app could not connect to the mail server. Check smtp_host and "
            "smtp_port, then confirm your hosting provider allows SMTP traffic."
        )
    if isinstance(error, ValueError):
        return "The SMTP port setting is invalid. Set smtp_port to a number, usually 587 or 465."
    return (
        "The mail server refused the message. Check the SMTP host, port, security "
        "mode, username, and password."
    )


def send_email_notification_detailed(settings, recipient, subject, body):
    """Send a message and return (success, safe diagnostic)."""
    if not email_settings_ready(settings):
        return False, "SMTP settings are incomplete."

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
        return True, None
    except (OSError, smtplib.SMTPException, ValueError) as error:
        diagnostic = _smtp_failure_message(error)
        logger.warning(
            "SMTP email send failed (%s): %s",
            type(error).__name__,
            diagnostic,
        )
        return False, diagnostic


def send_email_notification(settings, recipient, subject, body):
    """Compatibility wrapper for callers that only need a success flag."""
    sent, _ = send_email_notification_detailed(settings, recipient, subject, body)
    return sent
