import re

WARNING_PATTERNS = {
    "OTP request": [r"\botp\b", r"one[- ]time password"],
    "PIN request": [r"\bupi pin\b", r"\batm pin\b", r"\bcard pin\b"],
    "Urgent pressure": [r"\bimmediately\b", r"urgent payment", r"\bact now\b", r"within \d+ (hours?|minutes?)"],
    "Account threat": [r"account blocked", r"account suspended", r"kyc expired", r"account will be closed"],
    "Link present": [r"https?://", r"\bwww\."],
    "Prize claim": [r"you have won", r"claim your prize", r"lottery winner", r"cashback reward"],
}

WARNING_EXPLANATIONS = {
    "OTP request": "Scammers often ask for One-Time Passwords to approve unauthorized logins or payments.",
    "PIN request": "Legitimate banks and UPI apps do not ask you to enter your PIN to receive money.",
    "Urgent pressure": "Artificial deadlines push you to act fast before verifying the sender.",
    "Account threat": "Threats of account suspension or KYC expiry are common hooks to make you click links or share details.",
    "Link present": "Links can lead to lookalike domains; verify addresses independently rather than tapping directly.",
    "Prize claim": "Unexpected winnings or rewards are frequently used to bait fees or personal info.",
}


def analyze_scam_message(message: str) -> dict:
    if not isinstance(message, str) or not message.strip():
        return {
            "risk_level": "Unknown",
            "warnings": [],
            "explanations": {},
            "disclaimer": "Enter a message to analyze. Never paste OTPs, passwords, PINs, or CVVs.",
        }

    text = message.lower()
    warnings = []
    explanations = {}

    for label, patterns in WARNING_PATTERNS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            warnings.append(label)
            explanations[label] = WARNING_EXPLANATIONS[label]

    if len(warnings) >= 3:
        level = "High review priority"
    elif warnings:
        level = "Review recommended"
    else:
        level = "No obvious warning signs detected"

    return {
        "risk_level": level,
        "warnings": warnings,
        "explanations": explanations,
        "disclaimer": (
            "Heuristic warning check only—not a definitive verdict. "
            "Absence of flags does not guarantee a message is safe."
        ),
    }