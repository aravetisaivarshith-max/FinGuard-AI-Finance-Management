
import pandas as pd

from pathlib import Path
from collections import Counter


# ---------------------------------------
# 1. DATASET LOCATION
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "paysim.csv"


if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )


# ---------------------------------------
# 2. INITIALIZE COUNTERS
# ---------------------------------------

total_rows = 0

fraud_count = 0
legitimate_count = 0
unknown_label_count = 0

type_counts = Counter()
missing_counts = Counter()

amount_sum = 0
amount_min = float("inf")
amount_max = float("-inf")

step_min = float("inf")
step_max = float("-inf")

required_columns = {
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud"
}

first_fraud_examples = None


# ---------------------------------------
# 3. READ CSV IN SMALLER BATCHES
# ---------------------------------------

print("Starting PaySim dataset inspection...")
print("Processing in batches of 200,000 rows.")

for chunk in pd.read_csv(
    DATA_PATH,
    chunksize=200_000,
    low_memory=False
):

    # Verify required columns.
    if not required_columns.issubset(chunk.columns):

        missing = required_columns - set(chunk.columns)

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    total_rows += len(chunk)

    # Count missing values.
    missing_counts.update(
        chunk.isna().sum().to_dict()
    )

    # Count transaction types.
    type_counts.update(
        chunk["type"].value_counts(dropna=False).to_dict()
    )

    # Count fraud labels.
    labels = pd.to_numeric(
        chunk["isFraud"],
        errors="coerce"
    )

    fraud_count += int((labels == 1).sum())

    legitimate_count += int((labels == 0).sum())

    unknown_label_count += int(
        (~labels.isin([0, 1])).sum()
    )

    # Analyze transaction amounts.
    amounts = pd.to_numeric(
        chunk["amount"],
        errors="coerce"
    ).dropna()

    if not amounts.empty:

        amount_sum += amounts.sum()

        amount_min = min(
            amount_min,
            amounts.min()
        )

        amount_max = max(
            amount_max,
            amounts.max()
        )

    # Analyze time steps.
    steps = pd.to_numeric(
        chunk["step"],
        errors="coerce"
    ).dropna()

    if not steps.empty:

        step_min = min(step_min, steps.min())
        step_max = max(step_max, steps.max())

    # Capture a few fraud examples.
    if first_fraud_examples is None:

        fraud_rows = chunk[labels == 1]

        if not fraud_rows.empty:

            first_fraud_examples = fraud_rows[
                ["step", "type", "amount", "isFraud"]
            ].head(5)

    print(
        f"Processed {total_rows:,} transactions..."
    )


# ---------------------------------------
# 4. DISPLAY DATASET SUMMARY
# ---------------------------------------

print("\n" + "=" * 45)
print("PAYSim DATASET INSPECTION REPORT")
print("=" * 45)

print(f"\nTotal transactions: {total_rows:,}")

print(f"Fraudulent transactions: {fraud_count:,}")

print(f"Legitimate transactions: {legitimate_count:,}")

print(f"Unknown labels: {unknown_label_count:,}")


# ---------------------------------------
# 5. FRAUD PERCENTAGE
# ---------------------------------------

if total_rows > 0:

    fraud_percentage = (
        fraud_count / total_rows
    ) * 100

    legitimate_percentage = (
        legitimate_count / total_rows
    ) * 100

    print("\nFRAUD DISTRIBUTION")

    print(f"Fraud: {fraud_percentage:.5f}%")

    print(
        f"Legitimate: {legitimate_percentage:.5f}%"
    )


# ---------------------------------------
# 6. TRANSACTION TYPES
# ---------------------------------------

print("\nTRANSACTION TYPES")

for transaction_type, count in type_counts.items():

    print(
        f"{transaction_type}: {count:,}"
    )


# ---------------------------------------
# 7. AMOUNT STATISTICS
# ---------------------------------------

print("\nTRANSACTION AMOUNT ANALYSIS")

if amount_min != float("inf"):

    average_amount = amount_sum / (
        total_rows
        - missing_counts.get("amount", 0)
    )

    print(f"Minimum amount: {amount_min:,.2f}")

    print(f"Maximum amount: {amount_max:,.2f}")

    print(f"Average amount: {average_amount:,.2f}")


# ---------------------------------------
# 8. MISSING VALUES
# ---------------------------------------

print("\nMISSING VALUE ANALYSIS")

if any(missing_counts.values()):

    for column, count in missing_counts.items():

        if count > 0:

            print(f"{column}: {count:,}")

else:

    print("No missing values found.")


# ---------------------------------------
# 9. TIME RANGE
# ---------------------------------------

print("\nTIME STEP RANGE")

print(f"Minimum step: {step_min}")

print(f"Maximum step: {step_max}")


# ---------------------------------------
# 10. SAMPLE FRAUD TRANSACTIONS
# ---------------------------------------

print("\nSAMPLE FRAUD TRANSACTIONS")

if first_fraud_examples is not None:

    print(first_fraud_examples.to_string(index=False))

else:

    print("No fraudulent examples found.")


print("\n" + "=" * 45)
print("DATASET INSPECTION COMPLETED")
print("=" * 45)
