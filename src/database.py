import os
import sqlite3
from pathlib import Path
from datetime import date
from math import isfinite


# --------------------------------
# 1. DATABASE LOCATION
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

DB_PATH = Path("/tmp/finguard.db") if Path("/mount/src").exists() else DATA_DIR / "finguard.db"


# --------------------------------
# 2. DATABASE CONNECTION
# --------------------------------

def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection

# --------------------------------
# 3. CREATE DATABASE TABLE
# --------------------------------

def initialize_db():

    create_users_table()

    connection = get_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS transactions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER,

                transaction_date TEXT NOT NULL,

                description TEXT NOT NULL,

                amount REAL NOT NULL CHECK(amount > 0),

                transaction_type TEXT NOT NULL
                    CHECK(transaction_type IN ('income', 'expense')),

                category TEXT NOT NULL DEFAULT 'Uncategorized',

                payment_method TEXT,

                notes TEXT,

                account_balance REAL,

                created_at TEXT DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        transaction_columns = connection.execute(
            "PRAGMA table_info(transactions)"
        ).fetchall()
        if "account_balance" not in [column["name"] for column in transaction_columns]:
            connection.execute(
                "ALTER TABLE transactions ADD COLUMN account_balance REAL"
            )

        connection.execute("""
            CREATE TABLE IF NOT EXISTS fraud_assessments (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER,

                transaction_type TEXT NOT NULL,

                amount REAL NOT NULL,

                fraud_score REAL NOT NULL,

                fraud_threshold REAL NOT NULL,

                fraud_flagged INTEGER NOT NULL,

                anomaly_score REAL,

                anomaly_threshold REAL,

                anomaly_flagged INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (user_id) REFERENCES users(id)

            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS savings_goals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                icon TEXT NOT NULL DEFAULT '🎯',
                goal_period TEXT NOT NULL DEFAULT 'monthly'
                    CHECK(goal_period IN ('monthly', 'yearly')),
                target_amount REAL NOT NULL CHECK(target_amount > 0),
                current_amount REAL NOT NULL DEFAULT 0
                    CHECK(current_amount >= 0 AND current_amount <= target_amount),
                due_date TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        goal_columns = connection.execute(
            "PRAGMA table_info(savings_goals)"
        ).fetchall()
        if "goal_period" not in [column["name"] for column in goal_columns]:
            connection.execute(
                "ALTER TABLE savings_goals "
                "ADD COLUMN goal_period TEXT NOT NULL DEFAULT 'monthly'"
            )

        connection.execute("""
            CREATE TABLE IF NOT EXISTS goal_notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                goal_id INTEGER NOT NULL,
                alert_type TEXT NOT NULL,
                period_key TEXT NOT NULL,
                message TEXT NOT NULL,
                email_sent INTEGER NOT NULL DEFAULT 0,
                email_attempted_at TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (goal_id) REFERENCES savings_goals(id) ON DELETE CASCADE,
                UNIQUE(user_id, goal_id, alert_type, period_key)
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS imported_statement_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                file_hash TEXT NOT NULL,
                imported_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                UNIQUE(user_id, file_hash)
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS user_budget_settings (
                user_id INTEGER PRIMARY KEY,
                cycle_start_day INTEGER NOT NULL DEFAULT 1
                    CHECK(cycle_start_day BETWEEN 1 AND 31),
                monthly_salary_limit REAL NOT NULL DEFAULT 0
                    CHECK(monthly_salary_limit >= 0),
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS category_budgets (
                user_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                monthly_limit REAL NOT NULL CHECK(monthly_limit > 0),
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, category),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS planned_expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'Bills',
                amount REAL NOT NULL CHECK(amount > 0),
                due_date TEXT NOT NULL,
                reminder_days_before INTEGER NOT NULL DEFAULT 1
                    CHECK(reminder_days_before BETWEEN 0 AND 30),
                email_reminder INTEGER NOT NULL DEFAULT 1
                    CHECK(email_reminder IN (0, 1)),
                email_sent_at TEXT,
                last_email_attempt_on TEXT,
                status TEXT NOT NULL DEFAULT 'planned'
                    CHECK(status IN ('planned', 'paid', 'cancelled')),
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_transaction_date
            ON transactions(transaction_date)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_planned_expenses_user_due
            ON planned_expenses(user_id, due_date, status)
        """)

        connection.commit()

    finally:
        connection.close()

    add_user_id_columns()
    create_user_indexes()

# --------------------------------
# 4. INSERT A TRANSACTION
# --------------------------------

def add_transaction(
    transaction_date,
    description,
    amount,
    transaction_type,
    category="Uncategorized",
    payment_method=None,
    notes=None,
    account_balance=None,
):

    description = description.strip()
    transaction_type = transaction_type.strip().lower()
    category = category.strip()

    if not description:
        raise ValueError("Description cannot be empty.")

    if not category:
        category = "Uncategorized"

    date.fromisoformat(transaction_date)

    amount = float(amount)

    if not isfinite(amount) or amount <= 0:
        raise ValueError("Amount must be a positive number.")

    if transaction_type not in ("income", "expense"):
        raise ValueError("Type must be income or expense.")

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            INSERT INTO transactions (
                transaction_date,
                description,
                amount,
                transaction_type,
                category,
                payment_method,
                notes,
                account_balance
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transaction_date,
                description,
                amount,
                transaction_type,
                category,
                payment_method,
                notes,
                account_balance,
            )
        )

        connection.commit()

        return cursor.lastrowid

    finally:
        connection.close()


# --------------------------------
# 5. GET ALL TRANSACTIONS
# --------------------------------

def get_transactions():

    connection = get_connection()

    try:
        cursor = connection.execute("""
            SELECT *
            FROM transactions
            ORDER BY transaction_date DESC, id DESC
        """)

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()


# --------------------------------
# 6. DELETE A TRANSACTION
# --------------------------------

def delete_transaction(transaction_id):

    connection = get_connection()

    try:
        cursor = connection.execute(
            "DELETE FROM transactions WHERE id = ?",
            (transaction_id,)
        )

        connection.commit()

        return cursor.rowcount > 0

    finally:
        connection.close()


# --------------------------------
# 7. RUN DATABASE INITIALIZATION
# --------------------------------

if __name__ == "__main__":

    initialize_db()

    print("FinGuard AI database initialized!")
    print("Database location:", DB_PATH)

def add_fraud_assessment(
    transaction_type,
    amount,
    fraud_score,
    fraud_threshold,
    fraud_flagged,
    anomaly_score=None,
    anomaly_threshold=None,
    anomaly_flagged=None
):
    transaction_type = transaction_type.strip().upper()

    if transaction_type not in ("TRANSFER", "CASH_OUT"):
        raise ValueError("Invalid transaction type.")

    amount = float(amount)
    fraud_score = float(fraud_score)
    fraud_threshold = float(fraud_threshold)

    if not all(isfinite(x) for x in (
        amount, fraud_score, fraud_threshold
    )):
        raise ValueError("Invalid assessment values.")

    if amount <= 0:
        raise ValueError("Amount must be positive.")

    if not 0 <= fraud_score <= 1:
        raise ValueError("Invalid fraud model score.")

    if not 0 <= fraud_threshold <= 1:
        raise ValueError("Invalid fraud threshold.")

    if anomaly_score is not None:

        anomaly_score = float(anomaly_score)
        anomaly_threshold = float(anomaly_threshold)

        if not all(isfinite(x) for x in (
            anomaly_score, anomaly_threshold
        )):
            raise ValueError("Invalid anomaly assessment.")

        if anomaly_flagged is None:
            raise ValueError("Anomaly result is required.")

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            INSERT INTO fraud_assessments (
                transaction_type,
                amount,
                fraud_score,
                fraud_threshold,
                fraud_flagged,
                anomaly_score,
                anomaly_threshold,
                anomaly_flagged
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transaction_type,
                amount,
                fraud_score,
                fraud_threshold,
                int(bool(fraud_flagged)),
                anomaly_score,
                anomaly_threshold,
                (
                    int(bool(anomaly_flagged))
                    if anomaly_flagged is not None
                    else None
                )
            )
        )

        connection.commit()
        return cursor.lastrowid

    finally:
        connection.close()


def get_fraud_assessments(limit=100, user_id=None):

    limit = int(limit)

    if limit < 1:
        raise ValueError("Limit must be positive.")

    connection = get_connection()

    try:
        if user_id is None:
            cursor = connection.execute(
                """
                SELECT *
                FROM fraud_assessments
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,)
            )
        else:
            cursor = connection.execute(
                """
                SELECT *
                FROM fraud_assessments
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit)
            )

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()

# --------------------------------
# USER AUTHENTICATION DATABASE
# --------------------------------

def create_users_table():
    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            google_sub TEXT UNIQUE NOT NULL,
            email TEXT NOT NULL,
            name TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


def get_or_create_user(google_sub, email, name):
    create_users_table()
    connection = get_connection()
    try:
        connection.execute("""
            INSERT INTO users (google_sub, email, name)
            VALUES (?, ?, ?)
            ON CONFLICT(google_sub)
            DO UPDATE SET
                email = excluded.email,
                name = excluded.name
        """, (google_sub, email, name))
        connection.commit()
        user = connection.execute("""
            SELECT id FROM users
            WHERE google_sub = ?
        """, (google_sub,)).fetchone()
        return user["id"]
    finally:
        connection.close()
def add_user_id_columns():
    connection = get_connection()

    for table in ("transactions", "fraud_assessments"):
        columns = connection.execute(
            f"PRAGMA table_info({table})"
        ).fetchall()

        column_names = [column["name"] for column in columns]

        if "user_id" not in column_names:
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN user_id INTEGER REFERENCES users(id)"
            )

    connection.commit()
    connection.close()
def create_user_indexes():
    connection = get_connection()

    connection.execute("""
        CREATE INDEX IF NOT EXISTS
        idx_transactions_user_date
        ON transactions(user_id, transaction_date)
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS
        idx_fraud_user_date
        ON fraud_assessments(user_id, created_at)
    """)

    connection.commit()
    connection.close()
def add_transaction_for_user(
    user_id,
    transaction_date,
    description,
    amount,
    transaction_type,
    category="Uncategorized",
    payment_method=None,
    notes=None,
    account_balance=None,
):
    amount = float(amount)

    if not isfinite(amount) or amount <= 0:
        raise ValueError("Amount must be a positive finite number.")
    if account_balance is not None:
        account_balance = float(account_balance)
        if not isfinite(account_balance):
            raise ValueError("Account balance must be a finite number.")

    connection = get_connection()

    try:
        cursor = connection.execute("""
            INSERT INTO transactions (
                user_id,
                transaction_date,
                description,
                amount,
                transaction_type,
                category,
                payment_method,
                notes,
                account_balance
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            transaction_date,
            description,
            amount,
            transaction_type,
            category,
            payment_method,
            notes,
            account_balance,
        ))

        connection.commit()
        return cursor.lastrowid

    finally:
        connection.close()
def get_transactions_for_user(user_id):
    connection = get_connection()

    try:
        rows = connection.execute("""
            SELECT *
            FROM transactions
            WHERE user_id = ?
            ORDER BY transaction_date DESC, id DESC
        """, (user_id,)).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()


def get_budget_settings_for_user(user_id):
    connection = get_connection()
    try:
        row = connection.execute(
            """
            SELECT cycle_start_day, monthly_salary_limit
            FROM user_budget_settings
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
        if row:
            return dict(row)
        return {"cycle_start_day": 1, "monthly_salary_limit": 0.0}
    finally:
        connection.close()


def save_budget_settings_for_user(user_id, cycle_start_day, monthly_salary_limit):
    cycle_start_day = int(cycle_start_day)
    monthly_salary_limit = float(monthly_salary_limit)
    if not 1 <= cycle_start_day <= 31:
        raise ValueError("Payday must be between the 1st and 31st.")
    if not isfinite(monthly_salary_limit) or monthly_salary_limit < 0:
        raise ValueError("Monthly salary limit must be a non-negative amount.")

    connection = get_connection()
    try:
        connection.execute(
            """
            INSERT INTO user_budget_settings (
                user_id, cycle_start_day, monthly_salary_limit, updated_at
            )
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id) DO UPDATE SET
                cycle_start_day = excluded.cycle_start_day,
                monthly_salary_limit = excluded.monthly_salary_limit,
                updated_at = CURRENT_TIMESTAMP
            """,
            (user_id, cycle_start_day, monthly_salary_limit),
        )
        connection.commit()
    finally:
        connection.close()


def get_category_budgets_for_user(user_id):
    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT category, monthly_limit
            FROM category_budgets
            WHERE user_id = ?
            ORDER BY category COLLATE NOCASE
            """,
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def save_category_budget_for_user(user_id, category, monthly_limit):
    category = str(category or "").strip()
    monthly_limit = float(monthly_limit)
    if not category:
        raise ValueError("Choose a category.")
    if not isfinite(monthly_limit) or monthly_limit <= 0:
        raise ValueError("Category limit must be a positive amount.")

    connection = get_connection()
    try:
        connection.execute(
            """
            INSERT INTO category_budgets (
                user_id, category, monthly_limit, updated_at
            )
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id, category) DO UPDATE SET
                monthly_limit = excluded.monthly_limit,
                updated_at = CURRENT_TIMESTAMP
            """,
            (user_id, category, monthly_limit),
        )
        connection.commit()
    finally:
        connection.close()


def delete_category_budget_for_user(user_id, category):
    connection = get_connection()
    try:
        cursor = connection.execute(
            "DELETE FROM category_budgets WHERE user_id = ? AND category = ?",
            (user_id, str(category)),
        )
        connection.commit()
        return cursor.rowcount > 0
    finally:
        connection.close()


def add_planned_expense_for_user(
    user_id,
    title,
    amount,
    due_date,
    category="Bills",
    reminder_days_before=1,
    email_reminder=True,
):
    title = str(title or "").strip()
    category = str(category or "Bills").strip() or "Bills"
    amount = float(amount)
    due_date = date.fromisoformat(str(due_date))
    reminder_days_before = int(reminder_days_before)
    if not title:
        raise ValueError("Expense name cannot be empty.")
    if not isfinite(amount) or amount <= 0:
        raise ValueError("Amount must be a positive number.")
    if due_date < date.today():
        raise ValueError("Choose today or a future due date.")
    if not 0 <= reminder_days_before <= 30:
        raise ValueError("Reminder lead time must be from 0 to 30 days.")

    connection = get_connection()
    try:
        cursor = connection.execute(
            """
            INSERT INTO planned_expenses (
                user_id, title, category, amount, due_date,
                reminder_days_before, email_reminder
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                title,
                category,
                amount,
                due_date.isoformat(),
                reminder_days_before,
                int(bool(email_reminder)),
            ),
        )
        connection.commit()
        return cursor.lastrowid
    finally:
        connection.close()


def get_planned_expenses_for_user(user_id):
    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT id, title, category, amount, due_date,
                   reminder_days_before, email_reminder, email_sent_at, status
            FROM planned_expenses
            WHERE user_id = ? AND status = 'planned'
            ORDER BY due_date, id
            """,
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_due_planned_expense_reminders_for_user(user_id, today=None):
    today = (today or date.today()).isoformat()
    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT id, title, category, amount, due_date, reminder_days_before
            FROM planned_expenses
            WHERE user_id = ?
              AND status = 'planned'
              AND email_reminder = 1
              AND email_sent_at IS NULL
              AND date(due_date, '-' || reminder_days_before || ' days') <= ?
              AND (last_email_attempt_on IS NULL OR last_email_attempt_on < ?)
            ORDER BY due_date, id
            """,
            (user_id, today, today),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def mark_planned_expense_email_attempt_for_user(user_id, expense_id, today=None):
    attempted_on = (today or date.today()).isoformat()
    connection = get_connection()
    try:
        cursor = connection.execute(
            """
            UPDATE planned_expenses
            SET last_email_attempt_on = ?
            WHERE user_id = ? AND id = ? AND status = 'planned'
            """,
            (attempted_on, user_id, expense_id),
        )
        connection.commit()
        return cursor.rowcount > 0
    finally:
        connection.close()


def mark_planned_expense_email_sent_for_user(user_id, expense_id):
    connection = get_connection()
    try:
        cursor = connection.execute(
            """
            UPDATE planned_expenses
            SET email_sent_at = CURRENT_TIMESTAMP
            WHERE user_id = ? AND id = ? AND status = 'planned'
            """,
            (user_id, expense_id),
        )
        connection.commit()
        return cursor.rowcount > 0
    finally:
        connection.close()


def complete_planned_expense_for_user(user_id, expense_id, transaction_date):
    transaction_date = date.fromisoformat(str(transaction_date)).isoformat()
    connection = get_connection()
    try:
        expense = connection.execute(
            """
            SELECT title, category, amount
            FROM planned_expenses
            WHERE user_id = ? AND id = ? AND status = 'planned'
            """,
            (user_id, expense_id),
        ).fetchone()
        if not expense:
            return False

        connection.execute(
            """
            INSERT INTO transactions (
                user_id, transaction_date, description, amount,
                transaction_type, category
            )
            VALUES (?, ?, ?, ?, 'expense', ?)
            """,
            (
                user_id,
                transaction_date,
                expense["title"],
                expense["amount"],
                expense["category"],
            ),
        )
        cursor = connection.execute(
            """
            UPDATE planned_expenses
            SET status = 'paid'
            WHERE user_id = ? AND id = ? AND status = 'planned'
            """,
            (user_id, expense_id),
        )
        if cursor.rowcount == 0:
            connection.rollback()
            return False
        connection.commit()
        return True
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def cancel_planned_expense_for_user(user_id, expense_id):
    connection = get_connection()
    try:
        cursor = connection.execute(
            """
            UPDATE planned_expenses
            SET status = 'cancelled'
            WHERE user_id = ? AND id = ? AND status = 'planned'
            """,
            (user_id, expense_id),
        )
        connection.commit()
        return cursor.rowcount > 0
    finally:
        connection.close()


def imported_statement_file_exists(user_id, file_hash):
    connection = get_connection()
    try:
        row = connection.execute(
            "SELECT 1 FROM imported_statement_files WHERE user_id = ? AND file_hash = ?",
            (user_id, file_hash),
        ).fetchone()
        return row is not None
    finally:
        connection.close()


def mark_statement_file_imported(user_id, file_hash):
    connection = get_connection()
    try:
        connection.execute(
            "INSERT OR IGNORE INTO imported_statement_files (user_id, file_hash) VALUES (?, ?)",
            (user_id, file_hash),
        )
        connection.commit()
    finally:
        connection.close()


def add_savings_goal_for_user(
    user_id,
    name,
    target_amount,
    goal_period="monthly",
    current_amount=0,
    icon="🎯",
    due_date=None,
):
    name = str(name).strip()
    goal_period = str(goal_period).strip().casefold()
    target_amount = float(target_amount)
    current_amount = float(current_amount)

    if not name:
        raise ValueError("Goal name cannot be empty.")
    if not isfinite(target_amount) or target_amount <= 0:
        raise ValueError("Target amount must be a positive number.")
    if goal_period not in {"monthly", "yearly"}:
        raise ValueError("Goal period must be monthly or yearly.")
    if not isfinite(current_amount) or current_amount < 0:
        raise ValueError("Current amount cannot be negative.")
    if current_amount > target_amount:
        raise ValueError("Current amount cannot be greater than the target.")
    if due_date:
        date.fromisoformat(str(due_date))

    connection = get_connection()
    try:
        cursor = connection.execute(
            """
            INSERT INTO savings_goals (
                user_id, name, icon, goal_period, target_amount,
                current_amount, due_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                name,
                icon,
                goal_period,
                target_amount,
                current_amount,
                due_date,
            ),
        )
        connection.commit()
        return cursor.lastrowid
    finally:
        connection.close()


def get_savings_goals_for_user(user_id):
    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT id, name, icon, goal_period, target_amount, current_amount, due_date
            FROM savings_goals
            WHERE user_id = ?
            ORDER BY CASE WHEN due_date IS NULL THEN 1 ELSE 0 END, due_date, id
            """,
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_or_create_goal_notification_for_user(
    user_id,
    goal_id,
    alert_type,
    period_key,
    message,
):
    connection = get_connection()
    try:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO goal_notifications (
                user_id, goal_id, alert_type, period_key, message
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, goal_id, alert_type, period_key, message),
        )
        connection.commit()
        row = connection.execute(
            """
            SELECT id, user_id, goal_id, alert_type, period_key,
                   message, email_sent, created_at
            FROM goal_notifications
            WHERE user_id = ? AND goal_id = ?
              AND alert_type = ? AND period_key = ?
            """,
            (user_id, goal_id, alert_type, period_key),
        ).fetchone()
        if not row:
            return None
        notification = dict(row)
        notification["created"] = cursor.rowcount > 0
        return notification
    finally:
        connection.close()


def get_pending_goal_notifications_for_user(user_id):
    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT id, goal_id, alert_type, period_key, message,
                   email_attempted_at, created_at
            FROM goal_notifications
            WHERE user_id = ? AND email_sent = 0
            ORDER BY id
            """,
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_goal_notifications_for_user(user_id, period_key):
    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT id, goal_id, alert_type, period_key, message,
                   email_sent, created_at
            FROM goal_notifications
            WHERE user_id = ? AND period_key = ?
            ORDER BY id
            """,
            (user_id, period_key),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_retryable_goal_notifications_for_user(user_id):
    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT id, goal_id, alert_type, period_key, message,
                   email_attempted_at, created_at
            FROM goal_notifications
            WHERE user_id = ? AND email_sent = 0
              AND (
                  email_attempted_at IS NULL
                  OR datetime(email_attempted_at) <= datetime('now', '-1 hour')
              )
            ORDER BY id
            """,
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def mark_goal_notification_email_attempted(user_id, notification_id):
    connection = get_connection()
    try:
        connection.execute(
            """
            UPDATE goal_notifications
            SET email_attempted_at = CURRENT_TIMESTAMP
            WHERE id = ? AND user_id = ? AND email_sent = 0
            """,
            (notification_id, user_id),
        )
        connection.commit()
    finally:
        connection.close()


def mark_goal_notification_email_sent(user_id, notification_id):
    connection = get_connection()
    try:
        cursor = connection.execute(
            """
            UPDATE goal_notifications
            SET email_sent = 1
            WHERE id = ? AND user_id = ?
            """,
            (notification_id, user_id),
        )
        connection.commit()
        return cursor.rowcount > 0
    finally:
        connection.close()


def update_savings_goal_progress_for_user(user_id, goal_id, current_amount):
    current_amount = float(current_amount)
    if not isfinite(current_amount) or current_amount < 0:
        raise ValueError("Current amount must be zero or more.")

    connection = get_connection()
    try:
        goal = connection.execute(
            """
            SELECT target_amount
            FROM savings_goals
            WHERE id = ? AND user_id = ?
            """,
            (goal_id, user_id),
        ).fetchone()
        if goal is None:
            return False
        if current_amount > float(goal["target_amount"]):
            raise ValueError("Current amount cannot be greater than the target.")

        cursor = connection.execute(
            """
            UPDATE savings_goals
            SET current_amount = ?
            WHERE id = ? AND user_id = ?
            """,
            (current_amount, goal_id, user_id),
        )
        connection.commit()
        return cursor.rowcount > 0
    finally:
        connection.close()
def delete_transaction_for_user(user_id, transaction_id):
    connection = get_connection()

    try:
        cursor = connection.execute("""
            DELETE FROM transactions
            WHERE id = ? AND user_id = ?
        """, (transaction_id, user_id))

        connection.commit()
        return cursor.rowcount > 0

    finally:
        connection.close()
def update_transaction_for_user(
    user_id,
    transaction_id,
    transaction_date,
    description,
    amount,
    transaction_type,
    category,
    payment_method,
    notes
):
    amount = float(amount)

    if not isfinite(amount) or amount <= 0:
        raise ValueError("Amount must be a positive finite number.")

    connection = get_connection()
    transaction_type = str(transaction_type).strip().lower()
    try:
        cursor = connection.execute("""
            UPDATE transactions
            SET
                transaction_date = ?,
                description = ?,
                amount = ?,
                transaction_type = ?,
                category = ?,
                payment_method = ?,
                notes = ?
            WHERE id = ? AND user_id = ?
        """, (
            transaction_date,
            description,
            amount,
            transaction_type,
            category,
            payment_method,
            notes,
            transaction_id,
            user_id
        ))

        connection.commit()
        return cursor.rowcount > 0

    finally:
        connection.close()
def save_fraud_assessment_for_user(
    user_id,
    transaction_type,
    amount,
    fraud_score,
    fraud_threshold,
    fraud_flagged,
    anomaly_score=None,
    anomaly_threshold=None,
    anomaly_flagged=None
):
    connection = get_connection()

    try:
        cursor = connection.execute("""
            INSERT INTO fraud_assessments (
                user_id,
                transaction_type,
                amount,
                fraud_score,
                fraud_threshold,
                fraud_flagged,
                anomaly_score,
                anomaly_threshold,
                anomaly_flagged
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            transaction_type,
            amount,
            fraud_score,
            fraud_threshold,
            int(bool(fraud_flagged)),
            anomaly_score,
            anomaly_threshold,
            (
                int(bool(anomaly_flagged))
                if anomaly_flagged is not None
                else None
            )
        ))

        connection.commit()
        return cursor.lastrowid

    finally:
        connection.close()
