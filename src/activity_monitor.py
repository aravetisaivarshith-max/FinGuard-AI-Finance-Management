
import pandas as pd


def find_possible_duplicates(transactions):

    if not transactions:
        return pd.DataFrame()

    df = pd.DataFrame(transactions).copy()

    required_columns = [
        "id",
        "transaction_date",
        "description",
        "amount",
        "transaction_type",
        "payment_method"
    ]

    if not set(required_columns).issubset(df.columns):
        raise ValueError(
            "Transaction data is missing required columns."
        )

    # Normalize descriptions.
    df["normalized_description"] = (
        df["description"]
        .fillna("")
        .astype(str)
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Normalize payment methods.
    df["normalized_payment"] = (
        df["payment_method"]
        .fillna("unspecified")
        .astype(str)
        .str.casefold()
        .str.strip()
    )

    # Use matching transaction details.
    matching_columns = [
        "transaction_date",
        "normalized_description",
        "amount",
        "transaction_type",
        "normalized_payment"
    ]

    duplicate_mask = df.duplicated(
        subset=matching_columns,
        keep=False
    )

    duplicates = df[duplicate_mask].copy()

    if duplicates.empty:
        return pd.DataFrame()

    # Count how many matching records exist.
    duplicates["matching_transactions"] = (
        duplicates.groupby(matching_columns)["id"]
        .transform("count")
    )

    duplicates = duplicates.sort_values(
        matching_columns + ["id"]
    )

    return duplicates[
        [
            "id",
            "transaction_date",
            "description",
            "amount",
            "transaction_type",
            "payment_method",
            "matching_transactions"
        ]
    ].reset_index(drop=True)

def analyze_daily_frequency(transactions, alert_limit=5):
    """
    Count transactions per date and flag dates that
    reach the configured daily transaction limit.
    """

    columns = [
        "transaction_date",
        "transaction_count",
        "expense_count",
        "income_count",
        "total_amount"
    ]

    if not transactions:
        return pd.DataFrame(columns=columns), pd.DataFrame(columns=columns)

    df = pd.DataFrame(transactions).copy()

    required_columns = [
        "id",
        "transaction_date",
        "transaction_type",
        "amount"
    ]

    if not set(required_columns).issubset(df.columns):
        raise ValueError(
            "Transaction data is missing required columns."
        )

    # Validate and normalize dates.
    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"],
        errors="coerce"
    )

    df = df.dropna(subset=["transaction_date"]).copy()

    if df.empty:
        return pd.DataFrame(columns=columns), pd.DataFrame(columns=columns)

    df["transaction_date"] = (
        df["transaction_date"].dt.strftime("%Y-%m-%d")
    )

    df["amount"] = pd.to_numeric(
        df["amount"],
        errors="coerce"
    ).fillna(0)

    df["transaction_type"] = (
        df["transaction_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Count income and expense transactions separately.
    df["is_expense"] = (
        df["transaction_type"] == "expense"
    ).astype(int)

    df["is_income"] = (
        df["transaction_type"] == "income"
    ).astype(int)

    # Calculate daily activity.
    summary = (
        df.groupby("transaction_date")
        .agg(
            transaction_count=("id", "count"),
            expense_count=("is_expense", "sum"),
            income_count=("is_income", "sum"),
            total_amount=("amount", "sum")
        )
        .reset_index()
    )

    # Flag dates reaching the configured threshold.
    summary["high_frequency"] = (
        summary["transaction_count"] >= alert_limit
    )

    alerts = summary[
        summary["high_frequency"]
    ].copy()

    summary = summary.sort_values(
        "transaction_date",
        ascending=False
    ).reset_index(drop=True)

    alerts = alerts.sort_values(
        "transaction_date",
        ascending=False
    ).reset_index(drop=True)

    return summary, alerts

def analyze_unusual_spending(
    transactions,
    lookback_days=90,
    min_history=5,
    robust_z_threshold=3.5,
    fallback_multiplier=3.0
):
    """
    Identify unusually large expenses by comparing each
    transaction with earlier expenses in the same category.

    Requires at least five earlier transactions within
    the previous 90 days.
    """

    columns = [
        "id",
        "transaction_date",
        "description",
        "category",
        "amount",
        "history_count",
        "historical_median",
        "robust_score",
        "is_unusual",
        "reason"
    ]

    if not transactions:
        empty = pd.DataFrame(columns=columns)
        return empty, empty.copy()

    df = pd.DataFrame(transactions).copy()

    required_columns = [
        "id",
        "transaction_date",
        "description",
        "amount",
        "transaction_type",
        "category"
    ]

    if not set(required_columns).issubset(df.columns):
        raise ValueError(
            "Transaction data is missing required columns."
        )

    # ---------------------------------------
    # 1. CLEAN THE DATA
    # ---------------------------------------

    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"],
        errors="coerce"
    )

    df["amount"] = pd.to_numeric(
        df["amount"],
        errors="coerce"
    )

    df["transaction_type"] = (
        df["transaction_type"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["category_key"] = (
        df["category"]
        .fillna("Uncategorized")
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    # Only positive expense transactions are analyzed.
    expenses = df[
        (df["transaction_type"] == "expense")
        & (df["amount"] > 0)
        & df["transaction_date"].notna()
    ].copy()

    expenses = expenses.sort_values(
        ["transaction_date", "id"]
    )

    # ---------------------------------------
    # 2. BUILD HISTORICAL COMPARISONS
    # ---------------------------------------

    results = []

    for _, current in expenses.iterrows():

        current_date = current["transaction_date"]

        current_amount = float(current["amount"])

        current_category = current["category_key"]

        # Only transactions from earlier dates
        # in the same category are considered.

        history_start = (
            current_date - pd.Timedelta(days=lookback_days)
        )

        history = expenses[
            (expenses["transaction_date"] < current_date)
            & (expenses["transaction_date"] >= history_start)
            & (
                expenses["category_key"]
                == current_category
            )
        ]

        history_count = len(history)

        # Require enough earlier transactions.
        if history_count < min_history:
            continue

        # -----------------------------------
        # 3. CALCULATE HISTORICAL BASELINE
        # -----------------------------------

        historical_amounts = history["amount"]

        historical_median = float(
            historical_amounts.median()
        )

        absolute_deviations = (
            historical_amounts - historical_median
        ).abs()

        mad = float(
            absolute_deviations.median()
        )

        # -----------------------------------
        # 4. DETECT UNUSUAL SPENDING
        # -----------------------------------

        if mad > 0:

            robust_score = (
                0.6745
                * (current_amount - historical_median)
                / mad
            )

            is_unusual = (
                robust_score >= robust_z_threshold
            )

            reason = (
                "Expense is substantially higher "
                "than the historical category pattern."
            )

        else:

            # Fallback for histories with no variation.
            robust_score = None

            is_unusual = (
                current_amount
                >= historical_median * fallback_multiplier
            )

            reason = (
                "Expense is substantially higher "
                "than the historical median."
            )

        if is_unusual:

            reason = (
                "Potentially unusual amount compared "
                "with previous spending in this category."
            )

        else:

            reason = (
                "Amount is within the configured "
                "historical spending threshold."
            )

        results.append({
            "id": current["id"],
            "transaction_date": current_date.strftime("%Y-%m-%d"),
            "description": current["description"],
            "category": current["category"],
            "amount": current_amount,
            "history_count": history_count,
            "historical_median": round(
                historical_median, 2
            ),
            "robust_score": (
                round(robust_score, 2)
                if robust_score is not None
                else None
            ),
            "is_unusual": bool(is_unusual),
            "reason": reason
        })

    # ---------------------------------------
    # 5. RETURN RESULTS
    # ---------------------------------------

    report = pd.DataFrame(
        results,
        columns=columns
    )

    if report.empty:
        return report, report.copy()

    alerts = report[
        report["is_unusual"]
    ].copy()

    return report, alerts
