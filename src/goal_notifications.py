from datetime import date

from src.database import (
    get_savings_goals_for_user,
    get_transactions_for_user,
    get_or_create_goal_notification_for_user,
    get_goal_notifications_for_user,
    get_pending_goal_notifications_for_user,
    get_retryable_goal_notifications_for_user,
    mark_goal_notification_email_attempted,
    mark_goal_notification_email_sent,
)
from src.email_notifications import email_settings_ready, send_email_notification


def evaluate_goal_notifications(user_id, recipient, smtp_settings, today=None):
    """Check this month's tracked cash flow and send each goal alert once."""
    today = today or date.today()
    period_key = today.strftime("%Y-%m")
    monthly_income = 0.0
    monthly_expenses = 0.0

    for transaction in get_transactions_for_user(user_id):
        transaction_date = str(transaction.get("transaction_date", ""))[:10]
        if transaction_date[:7] != period_key:
            continue
        amount = float(transaction.get("amount") or 0)
        transaction_type = str(transaction.get("transaction_type", "")).casefold()
        if transaction_type == "income":
            monthly_income += amount
        elif transaction_type == "expense":
            monthly_expenses += amount

    monthly_balance = monthly_income - monthly_expenses
    created_notifications = []

    for goal in get_savings_goals_for_user(user_id):
        goal_period = str(goal.get("goal_period", "monthly")).casefold()
        target = float(goal["target_amount"])
        monthly_target = target / 12 if goal_period == "yearly" else target
        goal_name = str(goal["name"])

        if monthly_balance >= monthly_target:
            message = (
                f"Your {goal_period} goal '{goal_name}' is ready. "
                f"This month's recorded balance is ₹{monthly_balance:,.2f}, "
                f"meeting the monthly savings target of ₹{monthly_target:,.2f}."
            )
            notification = get_or_create_goal_notification_for_user(
                user_id,
                goal["id"],
                "amount_ready",
                period_key,
                message,
            )
            if notification and notification["created"]:
                created_notifications.append(notification)

        planned_spending = max(monthly_income - monthly_target, 0.0)
        if monthly_expenses > planned_spending:
            message = (
                f"Spending alert for '{goal_name}': this month's recorded "
                f"expenses are ₹{monthly_expenses:,.2f}. That is above the "
                f"₹{planned_spending:,.2f} spending amount that leaves "
                f"₹{monthly_target:,.2f} for this month's savings target."
            )
            notification = get_or_create_goal_notification_for_user(
                user_id,
                goal["id"],
                "spending_over_plan",
                period_key,
                message,
            )
            if notification and notification["created"]:
                created_notifications.append(notification)

    smtp_configured = email_settings_ready(smtp_settings)
    retryable = get_retryable_goal_notifications_for_user(user_id)
    sent_count = 0
    if smtp_configured and recipient:
        for notification in retryable:
            mark_goal_notification_email_attempted(user_id, notification["id"])
            subject = "FinGuard AI · Goal update"
            if send_email_notification(
                smtp_settings,
                recipient,
                subject,
                notification["message"],
            ):
                mark_goal_notification_email_sent(user_id, notification["id"])
                sent_count += 1

    return {
        "monthly_income": monthly_income,
        "monthly_expenses": monthly_expenses,
        "monthly_balance": monthly_balance,
        "monthly_period": period_key,
        "new_notifications": created_notifications,
        "notifications": get_goal_notifications_for_user(user_id, period_key),
        "pending_email_count": len(get_pending_goal_notifications_for_user(user_id)),
        "emails_sent": sent_count,
        "email_configured": smtp_configured,
    }
