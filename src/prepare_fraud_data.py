
import pandas as pd

from pathlib import Path


# ---------------------------------------
# 1. FILE LOCATIONS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "raw" / "paysim.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_PATH = OUTPUT_DIR / "paysim_fraud_transactions.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"PaySim dataset not found: {INPUT_PATH}"
    )


# ---------------------------------------
# 2. SETTINGS
# ---------------------------------------

CHUNK_SIZE = 200_000

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "isFraud",
    "isFlaggedFraud"
]

VALID_TYPES = ["TRANSFER", "CASH_OUT"]


# ---------------------------------------
# 3. COUNTERS
# ---------------------------------------

total_transactions = 0
filtered_transactions = 0

fraud_count = 0
legitimate_count = 0

fraud_by_type = {
    "TRANSFER": 0,
    "CASH_OUT": 0
}

type_counts = {
    "TRANSFER": 0,
    "CASH_OUT": 0
}

flagged_count = 0
flagged_fraud_count = 0

first_chunk = True


# ---------------------------------------
# 4. PROCESS DATA IN CHUNKS
# ---------------------------------------

print("Preparing fraud detection dataset...")

for chunk in pd.read_csv(
    INPUT_PATH,
    usecols=REQUIRED_COLUMNS,
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    total_transactions += len(chunk)

    # Convert numerical columns safely.
    for column in ["step", "amount", "isFraud", "isFlaggedFraud"]:
        chunk[column] = pd.to_numeric(
            chunk[column],
            errors="coerce"
        )

    # Check the existing rule-based flag
    # on the original complete dataset.
    flags = chunk["isFlaggedFraud"].fillna(0).eq(1)
    labels = chunk["isFraud"].eq(1)

    flagged_count += int(flags.sum())

    flagged_fraud_count += int(
        (flags & labels).sum()
    )

    # Normalize transaction types.
    chunk["type"] = (
        chunk["type"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    # Remove invalid records.
    chunk = chunk.dropna(
        subset=["step", "amount", "isFraud", "type"]
    )

    chunk = chunk[
        chunk["step"].ge(1)
        & chunk["amount"].ge(0)
        & chunk["isFraud"].isin([0, 1])
    ]

    # Keep only transfer and cash-out.
    filtered = chunk[
        chunk["type"].isin(VALID_TYPES)
    ].copy()

    if filtered.empty:
        continue

    # Count transactions by type.
    for transaction_type in VALID_TYPES:

        subset = filtered[
            filtered["type"] == transaction_type
        ]

        type_counts[transaction_type] += len(subset)

        fraud_by_type[transaction_type] += int(
            subset["isFraud"].eq(1).sum()
        )

    # Count labels.
    fraud_count += int(
        filtered["isFraud"].eq(1).sum()
    )

    legitimate_count += int(
        filtered["isFraud"].eq(0).sum()
    )

    filtered_transactions += len(filtered)

    # Keep only the features required for
    # our first fraud-detection experiment.
    output = filtered[
        ["step", "type", "amount", "isFraud"]
    ]

    # Write each batch to the output CSV.
    output.to_csv(
        OUTPUT_PATH,
        index=False,
        mode="w" if first_chunk else "a",
        header=first_chunk
    )

    first_chunk = False

    print(
        f"Processed {total_transactions:,} / "
        f"6,362,620 transactions"
    )


# ---------------------------------------
# 5. DISPLAY RESULTS
# ---------------------------------------

print("\n" + "=" * 45)
print("FRAUD DATA PREPARATION REPORT")
print("=" * 45)

print(f"Original transactions: {total_transactions:,}")

print(f"Filtered transactions: {filtered_transactions:,}")

print(f"Fraudulent transactions: {fraud_count:,}")

print(f"Legitimate transactions: {legitimate_count:,}")

print("\nTRANSACTION TYPE BREAKDOWN")

for transaction_type in VALID_TYPES:

    print(
        f"{transaction_type}: "
        f"{type_counts[transaction_type]:,}"
    )

    print(
        f"  Fraud cases: "
        f"{fraud_by_type[transaction_type]:,}"
    )

if filtered_transactions:

    fraud_percentage = (
        fraud_count / filtered_transactions
    ) * 100

    print(
        f"\nFraud percentage in filtered data: "
        f"{fraud_percentage:.4f}%"
    )

print("\nEXISTING RULE-BASED FLAG")

print(f"Transactions flagged: {flagged_count:,}")

print(
    f"Fraud transactions caught by this rule: "
    f"{flagged_fraud_count:,}"
)

print("\nSaved dataset:")

print(OUTPUT_PATH)

print("\nFRAUD DATA PREPARATION COMPLETED!")
