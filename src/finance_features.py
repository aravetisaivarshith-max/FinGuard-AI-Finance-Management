"""Date-cycle and recurring-payment helpers used by the finance UI."""

from calendar import monthrange
from datetime import date, datetime, timedelta
from statistics import median
import re


def _as_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _month_date(year, month, day):
    month_days = monthrange(year, month)[1]
    return date(year, month, min(max(int(day), 1), month_days))


def _previous_month(year, month):
    return (year - 1, 12) if month == 1 else (year, month - 1)


def _next_month(year, month):
    return (year + 1, 1) if month == 12 else (year, month + 1)


def pay_cycle_window(as_of, cycle_start_day=1):
    """Return the current payday cycle as [start, end), clamping short months."""
    as_of = _as_date(as_of) or date.today()
    cycle_start_day = min(max(int(cycle_start_day), 1), 31)
    start_this_month = _month_date(as_of.year, as_of.month, cycle_start_day)

    if as_of >= start_this_month:
        start = start_this_month
    else:
        year, month = _previous_month(as_of.year, as_of.month)
        start = _month_date(year, month, cycle_start_day)

    year, month = _next_month(start.year, start.month)
    end = _month_date(year, month, cycle_start_day)
    return start, end


_PAYMENT_NOISE = {
    "upi", "dr", "cr", "wdl", "tfr", "payment", "paym", "paid", "sent",
    "at", "to", "from", "mandate", "transfer", "ref", "bill", "billpay",
    "imps", "neft", "rtgs", "pos", "txn", "transaction", "debit", "credit",
}


def _merchant_key(description):
    text = str(description or "").strip().casefold()
    upi_match = re.search(r"upi\s*/\s*(?:dr|cr)\s*/\s*\d+\s*/\s*([^/]+)", text)
    if upi_match:
        text = upi_match.group(1)
    else:
        text = re.sub(r"\b(?:wdl|tfr|payment|paym|sent|paid)\b", " ", text)

    text = re.sub(r"\d{4,}", " ", text)
    words = re.findall(r"[a-z]{2,}", text)
    words = [word for word in words if word not in _PAYMENT_NOISE]
    return " ".join(words[:3])


def find_recurring_expenses(transactions, as_of=None):
    """Infer likely monthly or weekly expenses from repeated similar payments.

    Results are estimates for display only; they do not create confirmed bills.
    """
    as_of = _as_date(as_of) or date.today()
    grouped = {}

    for row in transactions or []:
        if str(row.get("transaction_type", "")).strip().casefold() != "expense":
            continue
        transaction_date = _as_date(row.get("transaction_date"))
        if not transaction_date or transaction_date > as_of:
            continue
        try:
            amount = float(row.get("amount"))
        except (TypeError, ValueError):
            continue
        if amount <= 0:
            continue

        key = _merchant_key(row.get("description"))
        if not key or key in {
            "sbi expense", "sbi income", "bank expense", "bank income",
            "statement expense", "statement income", "transaction expense",
        }:
            continue
        grouped.setdefault(key, []).append((transaction_date, amount))

    reminders = []
    for key, entries in grouped.items():
        # Repeated imports or same-day splits should not create a fake cadence.
        unique_entries = sorted(set(entries), key=lambda item: item[0])
        if len(unique_entries) < 2:
            continue

        amounts = [amount for _, amount in unique_entries]
        typical_amount = median(amounts)
        if max(amounts) - min(amounts) > max(25.0, typical_amount * 0.35):
            continue

        gaps = [
            (unique_entries[index][0] - unique_entries[index - 1][0]).days
            for index in range(1, len(unique_entries))
        ]
        typical_gap = round(median(gaps))
        if 25 <= typical_gap <= 35:
            frequency = "Monthly"
        elif 6 <= typical_gap <= 8:
            frequency = "Weekly"
        else:
            continue

        on_cadence = sum(
            1 for gap in gaps
            if (22 <= gap <= 38 if frequency == "Monthly" else 5 <= gap <= 9)
        )
        if on_cadence != len(gaps):
            continue

        last_seen = unique_entries[-1][0]
        reminders.append({
            "merchant": " ".join(word.capitalize() for word in key.split()),
            "frequency": frequency,
            "typical_amount": typical_amount,
            "next_expected": last_seen + timedelta(days=typical_gap),
            "last_seen": last_seen,
            "occurrences": len(unique_entries),
        })

    return sorted(reminders, key=lambda item: item["next_expected"])
