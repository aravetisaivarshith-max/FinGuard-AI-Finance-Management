
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    average_precision_score
)


# ---------------------------------------
# 1. PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "fraud_random_forest.joblib"

TEST_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "model_ready"
    / "fraud_test.csv"
)


# ---------------------------------------
# 2. LOAD MODEL
# ---------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError("Random Forest model not found.")

if not TEST_PATH.exists():
    raise FileNotFoundError("Test dataset not found.")

saved = joblib.load(MODEL_PATH)

model = saved["model"]
threshold = saved["threshold"]

print("Random Forest model loaded.")
print("Decision threshold:", threshold)


# ---------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------

def create_features(df):

    features = pd.DataFrame(index=df.index)

    features["is_transfer"] = (
        df["type"].eq("TRANSFER").astype(int)
    )

    features["log_amount"] = np.log1p(
        df["amount"].clip(lower=0)
    )

    features["log_origin_balance"] = np.log1p(
        df["oldbalanceOrg"].clip(lower=0)
    )

    features["log_destination_balance"] = np.log1p(
        df["oldbalanceDest"].clip(lower=0)
    )

    ratio = (
        df["amount"] /
        (df["oldbalanceOrg"] + 1.0)
    )

    features["log_amount_balance_ratio"] = np.log1p(
        ratio.clip(lower=0)
    )

    return features


# ---------------------------------------
# 4. LOAD TEST DATA
# ---------------------------------------

print("\nLoading test dataset...")

df = pd.read_csv(TEST_PATH)

X = create_features(df)

y = df["isFraud"].astype(int)


# ---------------------------------------
# 5. FEATURE IMPORTANCE
# ---------------------------------------

print("\nFEATURE IMPORTANCE")
print("=" * 40)

importance = model.feature_importances_

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": importance
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

print(
    importance_df.to_string(
        index=False,
        formatters={
            "importance": lambda x: f"{x:.5f}"
        }
    )
)


# ---------------------------------------
# 6. TEST PREDICTIONS
# ---------------------------------------

print("\nAnalyzing test predictions...")

scores = model.predict_proba(X)[:, 1]

predictions = (
    scores >= threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y,
    predictions,
    labels=[0, 1]
).ravel()

print("\nCONFUSION MATRIX CHECK")

print("True positives:", tp)
print("False positives:", fp)
print("True negatives:", tn)
print("False negatives:", fn)

print(
    "Average precision:",
    average_precision_score(y, scores)
)


# ---------------------------------------
# 7. COMPARE FRAUD AND LEGITIMATE DATA
# ---------------------------------------

print("\nTRANSACTION PATTERN ANALYSIS")
print("=" * 40)

df["amount_balance_ratio"] = (
    df["amount"] /
    (df["oldbalanceOrg"] + 1.0)
)

for label, group in df.groupby("isFraud"):

    name = (
        "FRAUDULENT"
        if label == 1
        else "LEGITIMATE"
    )

    print(f"\n{name} TRANSACTIONS")

    print("Count:", len(group))

    print("\nTransaction type distribution:")

    print(
        group["type"].value_counts().to_string()
    )

    print("\nMedian transaction features:")

    print(
        group[
            [
                "amount",
                "oldbalanceOrg",
                "oldbalanceDest",
                "amount_balance_ratio"
            ]
        ].median().to_string()
    )


# ---------------------------------------
# 8. EXAMINE INCORRECT PREDICTIONS
# ---------------------------------------

df["predicted"] = predictions

df["model_score"] = scores

false_positives = df[
    (df["isFraud"] == 0)
    & (df["predicted"] == 1)
]

false_negatives = df[
    (df["isFraud"] == 1)
    & (df["predicted"] == 0)
]

show_columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "model_score"
]

print("\nFALSE POSITIVE EXAMPLES")

print(
    false_positives[show_columns]
    .head(10)
    .to_string(index=False)
)

print("\nFALSE NEGATIVE EXAMPLES")

print(
    false_negatives[show_columns]
    .head(10)
    .to_string(index=False)
)


# ---------------------------------------
# 9. FINAL REPORT
# ---------------------------------------

print("\n" + "=" * 40)

print("FRAUD MODEL AUDIT COMPLETED")

print("Model threshold:", threshold)

print("False positives:", fp)

print("False negatives:", fn)
