
from pathlib import Path

try:
    from src.category_rules import examples, smart_categorize
except ModuleNotFoundError:
    from category_rules import examples, smart_categorize
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "expense_training_data.csv"
MODEL_PATH = MODEL_DIR / "expense_category_model.joblib"


# ---------------------------------------
# 2. TRAINING EXAMPLES
# ---------------------------------------

# 3. CONVERT EXAMPLES INTO DATAFRAME
# ---------------------------------------

records = []

for category, descriptions in examples.items():

    for description in descriptions:

        records.append({
            "description": description,
            "category": category
        })

df = pd.DataFrame(records)

df.to_csv(DATA_PATH, index=False)

print("Training dataset created.")
print("Total examples:", len(df))


# ---------------------------------------
# 4. SEPARATE INPUT AND OUTPUT
# ---------------------------------------

X = df["description"]

y = df["category"]


# ---------------------------------------
# 5. SPLIT TRAINING AND TESTING DATA
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# ---------------------------------------
# 6. CREATE THE AI PIPELINE
# ---------------------------------------

model = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    )

])


# ---------------------------------------
# 7. TRAIN AND EVALUATE
# ---------------------------------------

print("\nTraining the AI model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel evaluation")
print("----------------------------")

print(f"Test accuracy: {accuracy:.2%}")

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# ---------------------------------------
# 8. TRAIN ON ALL EXAMPLES
# ---------------------------------------

# After evaluation, train the final model
# on the complete available training dataset.

model.fit(X, y)


# ---------------------------------------
# 9. SAVE THE TRAINED MODEL
# ---------------------------------------

joblib.dump(model, MODEL_PATH)

print("\nAI model saved successfully!")

print("Location:", MODEL_PATH)


# ---------------------------------------
# 10. TEST SAMPLE PREDICTIONS
# ---------------------------------------

test_transactions = [
    "Pharmacy purchase",
    "Medical store purchase",
    "Chemist shop medicine",
    "Prescription refill",
    "Swiggy dinner",
    "Uber ride",
    "Amazon shopping",
    "Laptop purchase"
]

print("\nSample AI predictions")
print("----------------------------")

for transaction in test_transactions:

    prediction = model.predict([transaction])[0]

    print(f"{transaction} --> {prediction}")
