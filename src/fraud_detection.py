
import numpy as np
import pandas as pd


def create_fraud_features(
    transaction_type,
    amount,
    oldbalance_org,
    oldbalance_dest
):
    """
    Prepare transaction details in exactly
    the same format used to train Random Forest.
    """

    transaction_type = transaction_type.strip().upper()

    if transaction_type not in ["TRANSFER", "CASH_OUT"]:
        raise ValueError(
            "Transaction type must be TRANSFER or CASH_OUT."
        )

    amount = float(amount)
    oldbalance_org = float(oldbalance_org)
    oldbalance_dest = float(oldbalance_dest)

    values = [
        amount,
        oldbalance_org,
        oldbalance_dest
    ]

    if not all(np.isfinite(value) for value in values):
        raise ValueError("All financial values must be finite numbers.")

    if any(value < 0 for value in values):
        raise ValueError("Financial values cannot be negative.")

    features = pd.DataFrame([{
        "is_transfer": int(transaction_type == "TRANSFER"),

        "log_amount": np.log1p(amount),

        "log_origin_balance": np.log1p(oldbalance_org),

        "log_destination_balance": np.log1p(oldbalance_dest),

        "log_amount_balance_ratio": np.log1p(
            amount / (oldbalance_org + 1.0)
        )
    }])

    return features
