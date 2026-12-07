import re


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
        "electricity payment","pg fee",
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
    """Match known transaction phrases, then use the optional model fallback."""
    text = re.sub(r"[^a-z0-9\s]", " ", str(description).casefold()).strip()
    tokens = set(text.split())

    for category, keywords in examples.items():
        for keyword in keywords:
            normalized = re.sub(r"[^a-z0-9\s]", " ", keyword.casefold()).strip()
            if (" " in normalized and normalized in text) or normalized in tokens:
                return category

    if ml_predict_fn is not None:
        return ml_predict_fn(description)

    return "Uncategorized"
