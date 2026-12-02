
from pathlib import Path
import re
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

examples = {

    "Food": [
        "swiggy food order",
        "zomato food delivery",
        "restaurant dinner",
        "grocery store",
        "supermarket groceries",
        "vegetable shop",
        "pizza order",
        "cafe coffee",
        "lunch meal",
        "bakery bread",
        "milk purchase",
        "food delivery",
        "fruit shop purchase",
        "snacks purchase",
        "dinner at restaurant","samosa", "dosa", "idli", "vada", "biryani", "chai", "tea", "coffee",
        "pani puri", "chaat", "paratha", "roti", "thali", "poha", "upma",
        "maggi", "noodles", "burger", "pizza", "sandwich", "shawarma", "momos",
        "sweet", "sweets", "jalebi", "gulab jamun", "bakery", "cake", "pastry",
        "juice", "lassi", "milkshake", "ice cream", "lunch", "dinner", "breakfast",
        "snack", "snacks", "canteen", "tiffin", "mess", "restaurant", "cafe",
        "hotel", "dhaba", "zomato", "swiggy", "dominos", "kfc", "mcdonalds",
        "starbucks", "groceries", "grocery", "fruits", "vegetables", "milk"
    ],

    "Shopping": [
    "amazon online shopping",
    "clothing store purchase",
    "shoes purchase",
    "shopping mall purchase",
    "fashion accessories",
    "watch purchase",
    "mobile phone case",
    "household shopping",
    "gift purchase",
    "department store purchase",
    "electronics purchase",
    "shirt purchase",
    "bag purchase",
    "furniture shopping",
    "online product order",
    "home decor purchase",
    "toy store purchase",
    "sports goods purchase",
    "laptop purchase",
    "kitchen appliance purchase",
    "retail store purchase","amazon", "flipkart", "myntra", "ajio", "meesho", "clothes", "shirt",
        "shoes", "mall", "dmart", "reliance trends"
    ],

    "Transportation": [
        "uber cab ride",
        "ola cab",
        "metro card recharge",
        "bus ticket",
        "train ticket",
        "petrol pump fuel",
        "vehicle parking fee",
        "auto rickshaw fare",
        "bike taxi ride",
        "airport taxi",
        "car servicing",
        "toll payment",
        "bus pass renewal",
        "fuel station payment",
        "cab booking","uber", "ola", "rapido", "auto", "rickshaw", "cab", "taxi", "metro",
        "bus", "train", "irctc", "flight", "petrol", "diesel", "fuel", "shell",
        "hpcl", "bpcl", "indian oil", "parking", "toll", "fastag"
    ],

    "Bills": [
        "electricity bill payment",
        "water bill payment",
        "internet broadband bill",
        "mobile recharge",
        "gas cylinder bill",
        "wifi monthly bill",
        "dth recharge",
        "postpaid phone bill",
        "utility bill",
        "house rent payment",
        "telephone bill",
        "internet subscription bill",
        "water connection bill",
        "electricity payment",
        "House Rent", "Gas Cylinder", "LPG", "DTH Recharge", "Postpaid Bill","Pg fee", "House Rent", "Gas Cylinder", "LPG", "DTH Recharge", "Postpaid Bill","Pg fee",
        "monthly maintenance bill","electricity", "bescom", "water bill", "wifi", "broadband", "jio",
        "airtel", "vi", "bsnl", "recharge", "gas cylinder", "lpg", "rent", "emi"
    ],

    "Education": [
        "college tuition fee",
        "university exam fee",
        "textbook purchase",
        "notebook stationery",
        "online programming course",
        "school fees",
        "lab fee payment",
        "study materials",
        "educational subscription",
        "library membership",
        "course enrollment",
        "college books",
        "classroom fee",
        "academic course payment",
        "stationery purchase"
    ],

    "Healthcare": [
        "pharmacy purchase",
        "pharmacy medicine purchase",
        "medicine purchase from pharmacy",
        "local pharmacy bill",
        "medical store purchase",
        "chemist shop medicine",
        "prescription medicine purchase",
        "prescription refill",
        "tablet purchase at pharmacy",
        "cough syrup purchase",
        "doctor consultation fee",
        "hospital bill payment",
        "medical lab test",
        "dental clinic visit",
        "health checkup",
        "eye examination",
        "medical supplies",
        "clinic appointment",
        "pharmacy receipt",
        "medicine shop bill",
        "healthcare payment",
        "prescribed tablets","pharmacy", "medical", "medicine", "apollo", "medplus", "doctor",
        "hospital", "clinic", "gym", "protein", "lab test"
    ],

    "Entertainment": [
        "movie cinema ticket",
        "netflix subscription",
        "spotify subscription",
        "concert ticket",
        "gaming subscription",
        "video streaming subscription",
        "sports event ticket",
        "bowling game",
        "amusement park entry",
        "theater ticket",
        "arcade game",
        "music app subscription",
        "theme park ticket",
        "movie booking",
        "game purchase","movie", "bookmyshow", "pvr", "inox", "netflix", "spotify", "prime video",
        "hotstar", "youtube premium", "game"
    ],

    "Salary": [
        "monthly salary credited",
        "salary deposit",
        "payroll credit",
        "company salary payment",
        "monthly wages received",
        "employer salary transfer",
        "salary for october",
        "paycheck received",
        "salary income",
        "monthly payroll",
        "salary credited to account",
        "employee salary"
    ],

    "Freelance": [
        "freelance project payment",
        "client invoice paid",
        "consulting fee received",
        "design project payment",
        "contract work income",
        "gig payment received",
        "web development client payment",
        "freelance writing payment",
        "service invoice received",
        "project completion payment",
        "client service payment",
        "freelance income"
    ],

    "Investment": [
        "mutual fund redemption",
        "dividend received",
        "stock sale proceeds",
        "interest income credited",
        "fixed deposit interest",
        "bond interest received",
        "investment return credited",
        "shares dividend",
        "mutual fund payout",
        "capital gains received",
        "investment income",
        "stock dividend payment"
    ],

    "Other": [
        "courier service fee",
        "laundry service payment",
        "charity donation",
        "home repair service",
        "miscellaneous purchase",
        "personal expense",
        "local service payment",
        "cleaning service fee",
        "pet supplies",
        "other payment",
        "household repair",
        "general service charge",
        "personal service",
        "donation payment",
        "maintenance service"
    ]
}
def smart_categorize(description: str, ml_predict_fn=None) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", description.lower()).strip()
    tokens = set(text.split())

    for category, keywords in examples.items():
        for kw in keywords:
            if (" " in kw and kw in text) or (kw in tokens):
                return category

    if ml_predict_fn is not None:
        return ml_predict_fn(description)

    return "Uncategorized"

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
