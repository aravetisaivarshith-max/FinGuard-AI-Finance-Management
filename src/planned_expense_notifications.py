"""Email reminders for user-planned future expenses."""

from datetime import date

from src.database import (
    get_due_planned_expense_reminders_for_user,
    mark_planned_expense_email_attempt_for_user,
    mark_planned_expense_email_sent_for_user,
)
from src.email_notifications import email_settings_ready, send_email_notification_detailed


def process_planned_expense_reminders(user_id, recipient, smtp_settings, today=None):
    """Send due reminders once per day when the app processes the signed-in user."""
    today = today or date.today()
    due_expenses = get_due_planned_expense_reminders_for_user(user_id, today)
    result = {
        "emails_sent": 0,
        "attempted": 0,
        "email_unconfigured": bool(due_expenses) and not email_settings_ready(smtp_settings),
        "failures": [],
    }
    if not due_expenses or not recipient or not email_settings_ready(smtp_settings):
        return result

    for expense in due_expenses:
        if not mark_planned_expense_email_attempt_for_user(
            user_id, expense["id"], today
        ):
            continue

        due_date = date.fromisoformat(expense["due_date"])
        if due_date < today:
            subject = f"FinGuard reminder: {expense['title']} was due {due_date:%d %b}"
            timing = f"The scheduled due date ({due_date:%A, %d %B %Y}) has passed."
        elif due_date == today:
            subject = f"FinGuard reminder: {expense['title']} is due today"
            timing = f"It is scheduled for today ({due_date:%A, %d %B %Y})."
        else:
            subject = f"FinGuard reminder: {expense['title']} due {due_date:%d %b}"
            timing = f"It is scheduled for {due_date:%A, %d %B %Y}."

        body = (
            f"Reminder for your planned expense: {expense['title']}\n\n"
            f"{timing}\n"
            f"Amount: INR {float(expense['amount']):,.2f}\n"
            f"Category: {expense['category']}\n\n"
            "This is a reminder only. Update the planned expense in FinGuard if "
            "the date or amount changes."
        )
        sent, diagnostic = send_email_notification_detailed(
            smtp_settings, recipient, subject, body
        )
        result["attempted"] += 1
        if sent:
            mark_planned_expense_email_sent_for_user(user_id, expense["id"])
            result["emails_sent"] += 1
        else:
            result["failures"].append({
                "title": expense["title"],
                "diagnostic": diagnostic,
            })

    return result
