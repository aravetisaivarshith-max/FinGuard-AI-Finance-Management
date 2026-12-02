
import pandas as pd

from pathlib import Path


# ---------------------------------------
# 1. DATASET LOCATION
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "paysim_fraud_transactions.csv"
)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )


# ---------------------------------------
# 2. COUNT TRANSACTIONS BY TIME STEP
# ---------------------------------------

step_counts = {}

print("Analyzing chronological transaction distribution...")

for chunk in pd.read_csv(
    DATA_PATH,
    usecols=["step", "isFraud"],
    chunksize=200_000,
    dtype={
        "step": "int16",
        "isFraud": "int8"
    }
):

    grouped = chunk.groupby("step").agg(
        transactions=("isFraud", "size"),
        fraud_cases=("isFraud", "sum")
    )

    for step, row in grouped.iterrows():

        step = int(step)

        if step not in step_counts:
            step_counts[step] = [0, 0]

        step_counts[step][0] += int(row["transactions"])
        step_counts[step][1] += int(row["fraud_cases"])


# ---------------------------------------
# 3. CREATE TIME SUMMARY
# ---------------------------------------

summary = pd.DataFrame.from_dict(
    step_counts,
    orient="index",
    columns=["transactions", "fraud_cases"]
)

summary.index.name = "step"

summary = summary.sort_index()

summary["legitimate_cases"] = (
    summary["transactions"] - summary["fraud_cases"]
)

summary["cumulative_transactions"] = (
    summary["transactions"].cumsum()
)


# ---------------------------------------
# 4. FIND CHRONOLOGICAL CUT-OFFS
# ---------------------------------------

total = int(summary["transactions"].sum())

train_target = total * 0.70
validation_target = total * 0.85

train_cutoff = int(
    summary[
        summary["cumulative_transactions"] >= train_target
    ].index[0]
)

validation_cutoff = int(
    summary[
        summary["cumulative_transactions"] >= validation_target
    ].index[0]
)


# ---------------------------------------
# 5. CALCULATE SPLIT STATISTICS
# ---------------------------------------

train = summary.loc[:train_cutoff]

validation = summary.loc[
    (summary.index > train_cutoff)
    & (summary.index <= validation_cutoff)
]

test = summary.loc[
    summary.index > validation_cutoff
]


def print_split(name, data):

    transaction_count = int(data["transactions"].sum())

    fraud_count = int(data["fraud_cases"].sum())

    legitimate_count = (
        transaction_count - fraud_count
    )

    fraud_percentage = (
        fraud_count / transaction_count * 100
        if transaction_count else 0
    )

    print(f"\n{name}")

    print("-" * 35)

    print(f"Transactions: {transaction_count:,}")

    print(f"Fraud cases: {fraud_count:,}")

    print(f"Legitimate cases: {legitimate_count:,}")

    print(f"Fraud percentage: {fraud_percentage:.4f}%")

    if not data.empty:

        print(
            f"Time steps: {data.index.min()} "
            f"to {data.index.max()}"
        )


# ---------------------------------------
# 6. DISPLAY THE RESULTS
# ---------------------------------------

print("\nTEMPORAL SPLIT REPORT")
print("=" * 40)

print(f"Total transactions: {total:,}")

print(f"Training cutoff: step {train_cutoff}")

print(
    f"Validation cutoff: step {validation_cutoff}"
)

print_split("TRAINING DATA", train)

print_split("VALIDATION DATA", validation)

print_split("TEST DATA", test)


# ---------------------------------------
# 7. CHECK WHETHER THE SPLIT IS USABLE
# ---------------------------------------

if (
    train["fraud_cases"].sum() == 0
    or validation["fraud_cases"].sum() == 0
    or test["fraud_cases"].sum() == 0
):

    print(
        "\nWARNING: At least one split has no fraud examples."
    )

    print(
        "We need to reconsider the evaluation strategy "
        "before training."
    )

else:

    print(
        "\nAll three splits contain fraud examples."
    )

    print(
        "Chronological split is ready for further review."
    )


print("\nTEMPORAL ANALYSIS COMPLETED!")
