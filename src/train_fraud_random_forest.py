
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "model_ready"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "fraud_train.csv"
VALIDATION_PATH = DATA_DIR / "fraud_validation.csv"
TEST_PATH = DATA_DIR / "fraud_test.csv"

MODEL_PATH = MODEL_DIR / "fraud_random_forest.joblib"

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud"
]


# ---------------------------------------
# 2. VERIFY DATASETS
# ---------------------------------------

for path in [TRAIN_PATH, VALIDATION_PATH, TEST_PATH]:

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )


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
        df["amount"] / (df["oldbalanceOrg"] + 1.0)
    )

    features["log_amount_balance_ratio"] = np.log1p(
        ratio.clip(lower=0)
    )

    return features


# ---------------------------------------
# 4. LOAD AND SAMPLE TRAINING DATA
# ---------------------------------------

print("\nLoading training data...")

fraud_parts = []
legitimate_parts = []

chunk_number = 0

for chunk in pd.read_csv(
    TRAIN_PATH,
    usecols=REQUIRED_COLUMNS,
    chunksize=200_000
):

    fraud_rows = chunk[
        chunk["isFraud"] == 1
    ]

    legitimate_rows = chunk[
        chunk["isFraud"] == 0
    ]

    # Keep every fraud example.
    if not fraud_rows.empty:
        fraud_parts.append(fraud_rows.copy())

    # Sample legitimate examples consistently
    # with the Logistic Regression experiment.
    if not legitimate_rows.empty:

        sampled = legitimate_rows.sample(
            n=min(10_000, len(legitimate_rows)),
            random_state=42 + chunk_number
        )

        legitimate_parts.append(sampled)

    chunk_number += 1

    print(f"Processed batch {chunk_number}")


fraud_data = pd.concat(
    fraud_parts,
    ignore_index=True
)

legitimate_data = pd.concat(
    legitimate_parts,
    ignore_index=True
)

train_df = pd.concat(
    [fraud_data, legitimate_data],
    ignore_index=True
)

train_df = train_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


print("\nTRAINING DATA SUMMARY")

print("Total examples:", f"{len(train_df):,}")

print(
    "Fraud examples:",
    f"{int(train_df['isFraud'].sum()):,}"
)


# ---------------------------------------
# 5. PREPARE FEATURES
# ---------------------------------------

X_train = create_features(train_df)

y_train = train_df["isFraud"].astype(int)


# ---------------------------------------
# 6. LOAD VALIDATION DATA
# ---------------------------------------

print("\nLoading validation dataset...")

validation_df = pd.read_csv(
    VALIDATION_PATH,
    usecols=REQUIRED_COLUMNS
)

X_validation = create_features(validation_df)

y_validation = validation_df["isFraud"].astype(int)


# ---------------------------------------
# 7. BUILD RANDOM FOREST MODEL
# ---------------------------------------

model = RandomForestClassifier(

    n_estimators=100,

    max_depth=12,

    min_samples_leaf=5,

    class_weight="balanced_subsample",

    n_jobs=-1,

    random_state=42

)


# ---------------------------------------
# 8. TRAIN THE MODEL
# ---------------------------------------

print("\nTraining Random Forest...")

model.fit(
    X_train,
    y_train
)

print("Random Forest training completed!")


# ---------------------------------------
# 9. VALIDATION PREDICTIONS
# ---------------------------------------

print("\nEvaluating validation data...")

validation_scores = model.predict_proba(
    X_validation
)[:, 1]

validation_ap = average_precision_score(
    y_validation,
    validation_scores
)

print(
    f"Validation Average Precision: {validation_ap:.6f}"
)


# ---------------------------------------
# 10. FIND THE BEST VALIDATION THRESHOLD
# ---------------------------------------

precisions, recalls, thresholds = precision_recall_curve(
    y_validation,
    validation_scores
)

f1_values = (
    2 * precisions[:-1] * recalls[:-1]
    / (
        precisions[:-1] + recalls[:-1] + 1e-10
    )
)

best_index = int(np.argmax(f1_values))

best_threshold = float(
    thresholds[best_index]
)

print(
    f"Selected threshold: {best_threshold:.6f}"
)


# ---------------------------------------
# 11. EVALUATION FUNCTION
# ---------------------------------------

def evaluate_model(name, y_true, scores, threshold):

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    ap = average_precision_score(
        y_true,
        scores
    )

    print(f"\n{name}")
    print("=" * 40)

    print(f"Average Precision: {ap:.6f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall: {recall:.4f}")

    print(f"F1-score: {f1:.4f}")

    print("\nConfusion Matrix")

    print(f"True Negatives: {tn:,}")

    print(f"False Positives: {fp:,}")

    print(f"False Negatives: {fn:,}")

    print(f"True Positives: {tp:,}")


evaluate_model(
    "VALIDATION RESULTS",
    y_validation,
    validation_scores,
    best_threshold
)


# ---------------------------------------
# 12. FINAL TEST EVALUATION
# ---------------------------------------

print("\nLoading test dataset...")

test_df = pd.read_csv(
    TEST_PATH,
    usecols=REQUIRED_COLUMNS
)

X_test = create_features(test_df)

y_test = test_df["isFraud"].astype(int)

print("Evaluating unseen test data...")

test_scores = model.predict_proba(
    X_test
)[:, 1]

evaluate_model(
    "FINAL TEST RESULTS",
    y_test,
    test_scores,
    best_threshold
)


# ---------------------------------------
# 13. SAVE THE MODEL
# ---------------------------------------

joblib.dump(
    {
        "model": model,
        "threshold": best_threshold,
        "features": list(X_train.columns)
    },
    MODEL_PATH
)


print("\n" + "=" * 40)

print("RANDOM FOREST MODEL SAVED!")

print("Location:")

print(MODEL_PATH)

print("\nRANDOM FOREST EXPERIMENT COMPLETED!")
