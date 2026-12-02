
import pandas as pd
from pathlib import Path


# ---------------------------------------
# 1. PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "raw" / "paysim.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "model_ready"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------
# 2. CONFIGURATION
# ---------------------------------------

CHUNK_SIZE = 200_000

# These are the chronological boundaries
# identified in our previous inspection.
TRAIN_END_STEP = 323
VALIDATION_END_STEP = 377

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud"
]

OUTPUT_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud"
]


# ---------------------------------------
# 3. OUTPUT FILES
# ---------------------------------------

files = {
    "train": OUTPUT_DIR / "fraud_train.csv",
    "validation": OUTPUT_DIR / "fraud_validation.csv",
    "test": OUTPUT_DIR / "fraud_test.csv"
}

stats = {
    name: {
        "rows": 0,
        "fraud": 0
    }
    for name in files
}

first_write = {
    name: True
    for name in files
}


# ---------------------------------------
# 4. CHECK INPUT
# ---------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"PaySim dataset not found: {INPUT_PATH}"
    )


# ---------------------------------------
# 5. PROCESS IN CHUNKS
# ---------------------------------------

print("Creating model-ready fraud datasets...")

for chunk in pd.read_csv(
    INPUT_PATH,
    usecols=REQUIRED_COLUMNS,
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    # Convert numerical columns.
    numeric_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "isFraud"
    ]

    for column in numeric_columns:

        chunk[column] = pd.to_numeric(
            chunk[column],
            errors="coerce"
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
        subset=REQUIRED_COLUMNS
    )

    chunk = chunk[
        chunk["type"].isin(["TRANSFER", "CASH_OUT"])
        & chunk["step"].between(1, 743)
        & chunk["amount"].ge(0)
        & chunk["oldbalanceOrg"].ge(0)
        & chunk["oldbalanceDest"].ge(0)
        & chunk["isFraud"].isin([0, 1])
    ].copy()

    if chunk.empty:
        continue

    chunk["isFraud"] = chunk["isFraud"].astype("int8")

    # -----------------------------------
    # CHRONOLOGICAL SPLITTING
    # -----------------------------------

    split_data = {
        "train": chunk[
            chunk["step"] <= TRAIN_END_STEP
        ],

        "validation": chunk[
            (chunk["step"] > TRAIN_END_STEP)
            & (chunk["step"] <= VALIDATION_END_STEP)
        ],

        "test": chunk[
            chunk["step"] > VALIDATION_END_STEP
        ]
    }

    # -----------------------------------
    # SAVE EACH SPLIT
    # -----------------------------------

    for split_name, split_df in split_data.items():

        if split_df.empty:
            continue

        output = split_df[OUTPUT_COLUMNS]

        output.to_csv(
            files[split_name],
            index=False,
            mode="w" if first_write[split_name] else "a",
            header=first_write[split_name]
        )

        first_write[split_name] = False

        stats[split_name]["rows"] += len(output)

        stats[split_name]["fraud"] += int(
            output["isFraud"].sum()
        )

    print("Processed another batch...")


# ---------------------------------------
# 6. PRINT FINAL REPORT
# ---------------------------------------

print("\nMODEL-READY DATASET REPORT")
print("=" * 40)

for name, result in stats.items():

    rows = result["rows"]
    fraud = result["fraud"]

    legitimate = rows - fraud

    rate = (
        fraud / rows * 100
        if rows else 0
    )

    print(f"\n{name.upper()}")

    print("Transactions:", f"{rows:,}")

    print("Fraud:", f"{fraud:,}")

    print("Legitimate:", f"{legitimate:,}")

    print("Fraud rate:", f"{rate:.4f}%")

    if rows:
        print("Saved:", files[name])


# ---------------------------------------
# 7. FINAL CHECK
# ---------------------------------------

total_rows = sum(
    item["rows"]
    for item in stats.values()
)

total_fraud = sum(
    item["fraud"]
    for item in stats.values()
)

print("\nFINAL VERIFICATION")

print("Total transactions:", f"{total_rows:,}")

print("Total fraud cases:", f"{total_fraud:,}")

if total_fraud == 8213:
    print("SUCCESS: All 8,213 fraud cases retained.")
else:
    print("WARNING: Fraud count differs from original dataset.")

print("\nFEATURE PREPARATION COMPLETED!")
