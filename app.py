
import streamlit as st
import pandas as pd
import numpy as np
import html
import hashlib
import calendar
from src.scam_detector import analyze_scam_message
import joblib
import plotly.express as px
from src.database import get_or_create_user
from src.category_rules import smart_categorize
from src.goal_notifications import evaluate_goal_notifications
from src.statement_import import parse_statement_file
from src.email_notifications import (
    email_settings_ready,
    send_email_notification_detailed,
)
from src.activity_monitor import (
    find_possible_duplicates,
    analyze_daily_frequency,
    analyze_unusual_spending
)
from pathlib import Path
from datetime import date, timedelta

from src.database import (
    initialize_db,
    add_transaction_for_user,
    get_transactions_for_user,
    add_savings_goal_for_user,
    get_savings_goals_for_user,
    update_transaction_for_user,
    delete_transaction_for_user,
    imported_statement_file_exists,
    mark_statement_file_imported,
    save_fraud_assessment_for_user,
    get_fraud_assessments,
    get_budget_settings_for_user,
    save_budget_settings_for_user,
    get_category_budgets_for_user,
    save_category_budget_for_user,
    delete_category_budget_for_user,
    add_planned_expense_for_user,
    get_planned_expenses_for_user,
    complete_planned_expense_for_user,
    cancel_planned_expense_for_user,
)

from src.fraud_detection import create_fraud_features
from src.finance_features import pay_cycle_window, find_recurring_expenses
from src.planned_expense_notifications import process_planned_expense_reminders


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

EXPENSE_MODEL_PATH = (
    BASE_DIR / "models" / "expense_category_model.joblib"
)

FRAUD_MODEL_PATH = (
    BASE_DIR / "models" / "fraud_random_forest.joblib"
)

ISOLATION_MODEL_PATH = (
    BASE_DIR / "models" / "isolation_forest.joblib"
)


# =====================================================
# 2. LOAD EXPENSE CLASSIFICATION MODEL
# =====================================================

@st.cache_resource
def load_category_model(model_path, model_version):

    path = Path(model_path)

    if not path.exists():
        return None

    return joblib.load(path)


expense_model_version = (
    EXPENSE_MODEL_PATH.stat().st_mtime_ns
    if EXPENSE_MODEL_PATH.exists()
    else 0
)

category_model = load_category_model(
    str(EXPENSE_MODEL_PATH),
    expense_model_version
)


# =====================================================
# 3. LOAD RANDOM FOREST FRAUD MODEL
# =====================================================

@st.cache_resource
def load_fraud_model(model_path, model_version):

    path = Path(model_path)

    if not path.exists():
        return None

    artifact = joblib.load(path)

    if (
        not isinstance(artifact, dict)
        or "model" not in artifact
        or "threshold" not in artifact
    ):
        raise ValueError("Invalid Random Forest model file.")

    return artifact


fraud_model_version = (
    FRAUD_MODEL_PATH.stat().st_mtime_ns
    if FRAUD_MODEL_PATH.exists()
    else 0
)

fraud_model_artifact = load_fraud_model(
    str(FRAUD_MODEL_PATH),
    fraud_model_version
)


# =====================================================
# 4. LOAD ISOLATION FOREST MODEL
# =====================================================

@st.cache_resource
def load_isolation_model(model_path, model_version):

    path = Path(model_path)

    if not path.exists():
        return None

    artifact = joblib.load(path)

    if (
        not isinstance(artifact, dict)
        or "model" not in artifact
        or "threshold" not in artifact
    ):
        raise ValueError("Invalid Isolation Forest model file.")

    return artifact


isolation_model_version = (
    ISOLATION_MODEL_PATH.stat().st_mtime_ns
    if ISOLATION_MODEL_PATH.exists()
    else 0
)

isolation_model_artifact = load_isolation_model(
    str(ISOLATION_MODEL_PATH),
    isolation_model_version
)


# =====================================================
# 5. INITIALIZE DATABASE
# =====================================================

st.set_page_config(
    page_title="FinGuard AI",
    page_icon="🛡️",
    layout="wide"
)
st.markdown("""
<style>
/* App & Sidebar Canvas */
.stApp {
    background-color: #06090F;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background-color: #0A0E17;
    border-right: 1px solid #1C2434;
}

/* Dashboard Cards */
.fg-card {
    background-color: #0D121D;
    border: 1px solid #1C2434;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    transition: transform 0.18s ease, border-color 0.18s ease;
}
.fg-card:hover {
    transform: translateY(-2px);
    border-color: #2B3952;
}

/* Featured Mint-Emerald KPI Card (Net Balance / Worth) */
.fg-card-hero {
    background: linear-gradient(135deg, #10E88A 0%, #05B869 100%);
    color: #04130C;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 10px 28px rgba(16, 232, 138, 0.22);
}
.fg-card-hero .fg-label {
    color: #062818;
    font-weight: 700;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.fg-card-hero .fg-value {
    color: #03150C;
    font-weight: 800;
    font-size: 2rem;
    margin-top: 4px;
}

/* Standard KPI Typography */
.fg-label {
    color: #8A99B5;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.fg-value {
    color: #F8FAFC;
    font-size: 1.9rem;
    font-weight: 700;
    margin-top: 4px;
}
.fg-pos { color: #10E88A; font-size: 0.85rem; font-weight: 600; }
.fg-neg { color: #F45B69; font-size: 0.85rem; font-weight: 600; }

/* Primary Buttons */
.stButton > button {
    background: linear-gradient(135deg, #10E88A 0%, #06C170 100%);
    color: #04130C;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.25rem;
}
.stButton > button:hover {
    filter: brightness(1.08);
    color: #04130C;
}
</style>
""", unsafe_allow_html=True)
# =====================================================
# GOOGLE AUTHENTICATION
# =====================================================

if not st.user.is_logged_in:
    st.markdown("""
    <style>
        .stApp {
            background:
                radial-gradient(circle at 15% 15%, rgba(16, 232, 138, 0.16), transparent 38%),
                radial-gradient(circle at 85% 25%, rgba(16, 232, 138, 0.07), transparent 35%),
                linear-gradient(180deg, #06090F 0%, #0D121D 50%, #06090F 100%);
            color: #F1F5F9;
        }
        .brand-header {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            margin: 0 auto 22px auto;
            color: #F8FAFC;
            font-size: 27px;
            font-weight: 800;
            letter-spacing: -0.03em;
        }
        .brand-mark {
            display: grid;
            place-items: center;
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: rgba(16, 232, 138, 0.14);
            border: 1px solid rgba(16, 232, 138, 0.35);
            color: #10E88A;
            font-size: 15px;
            letter-spacing: -0.04em;
        }
        .hero-box {
            background: #0D121D;
            border: 1px solid #1C2434;
            border-radius: 20px;
            padding: 48px 36px;
            text-align: center;
            margin-top: 12px;
            margin-bottom: 28px;
            backdrop-filter: blur(10px);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(16, 232, 138, 0.12);
            color: #10E88A;
            border: 1px solid rgba(16, 232, 138, 0.32);
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 16px;
        }
        .hero-title {
            font-size: 46px;
            font-weight: 800;
            line-height: 1.12;
            letter-spacing: -0.03em;
            color: #FFFFFF;
            margin-bottom: 14px;
        }
        .hero-sub {
            font-size: 17px;
            color: #9CA3AF;
            max-width: 680px;
            margin: 0 auto 24px auto;
            line-height: 1.6;
        }
        .landing-card {
            background: #0D121D;
            border: 1px solid #1C2434;
            border-radius: 16px;
            padding: 24px;
            height: 100%;
        }
        .landing-card h4 {
            color: #FFFFFF;
            margin-bottom: 8px;
            font-size: 18px;
        }
        .landing-card p {
            color: #9CA3AF;
            font-size: 14px;
            line-height: 1.55;
            margin: 0;
        }
        .section-heading {
            text-align: center;
            font-size: 28px;
            font-weight: 700;
            color: #FFFFFF;
            margin: 36px 0 8px 0;
        }
        .section-desc {
            text-align: center;
            color: #9CA3AF;
            font-size: 15px;
            margin-bottom: 24px;
        }
        .stButton > button {
            background: linear-gradient(135deg, #10E88A 0%, #05B869 100%);
            color: #04130C;
            font-weight: 700;
            border: none;
            border-radius: 12px;
            padding: 12px 24px;
            font-size: 16px;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="brand-header"><span class="brand-mark">FG</span>'
        '<span>FinGuard AI</span></div>',
        unsafe_allow_html=True,
    )
    
    # --- HERO SECTION ---
    st.markdown("""
    <div class="hero-box">
        <div class="hero-badge">AI-Powered Personal Finance & Risk Intelligence</div>
        <div class="hero-title">Track Smarter. Spot Risks Early.</div>
        <div class="hero-sub">
            FinGuard AI combines automated expense categorization, interactive cash-flow analytics,
            behavioral anomaly alerts, and scam-message screening inside a private, user-isolated workspace.
        </div>
    </div>
    """, unsafe_allow_html=True)

    _, center_btn, _ = st.columns([1.2, 1, 1.2])
    with center_btn:
        st.button("Continue with Google", on_click=st.login, use_container_width=True)
        st.caption("Uses Google OpenID Connect strictly for account identity—never accesses Gmail or bank logins.")

    # --- SECTION 1: CORE CAPABILITIES ---
    st.markdown('<div class="section-heading">Everything in One Intelligent Workspace</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Built for clarity, personal data ownership, and explainable risk indicators.</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="landing-card">
            <h4>AI Expense Categorization</h4>
            <p>Automatically classifies transactions using TF-IDF & Logistic Regression while letting you review or override any label.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="landing-card">
            <h4>Cash-Flow & Savings Analytics</h4>
            <p>Visualizes monthly income vs. expenses, net savings rate, and top spending categories in real time.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="landing-card">
            <h4>Multi-Layer Risk & Scam Checks</h4>
            <p>Flags duplicate payments, unusual category spikes, PaySim fraud model signals, and suspicious SMS/chat lures.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # --- SECTION 2: HOW IT WORKS ---
    st.markdown('<div class="section-heading">How FinGuard AI Works</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Three simple steps from sign-in to actionable financial insight.</div>', unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("""
        <div class="landing-card">
            <h4>1. Private Google Sign-In</h4>
            <p>Your account is linked to your unique Google identity so every record, chart, and export stays isolated to you.</p>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown("""
        <div class="landing-card">
            <h4>2. Add or Import Transactions</h4>
            <p>Log expenses manually or bulk-upload CSV statements with automatic validation and AI category tagging.</p>
        </div>
        """, unsafe_allow_html=True)
    with s3:
        st.markdown("""
        <div class="landing-card">
            <h4>3. Review Insights & Alerts</h4>
            <p>Explore spending breakdowns, inspect duplicate or unusual-spend alerts, and screen suspicious messages safely.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.caption("FinGuard AI • Academic & Educational Prototype • Your data remains scoped to your authenticated account.")
    st.stop()

# =====================================================
# GET GOOGLE USER DETAILS
# =====================================================

google_user = st.user.to_dict()

google_sub = google_user.get("sub")
google_email = google_user.get("email")
google_name = google_user.get("name", "User")

if not google_sub or not google_email:
    st.error("Google account verification failed.")
    st.stop()

if google_user.get("email_verified") is False:
    st.error("Please use a verified Google account.")
    st.stop()


# =====================================================
# REGISTER / RETRIEVE DATABASE USER
# =====================================================

user_id = get_or_create_user(
    google_sub=google_sub,
    email=google_email,
    name=google_name
)


# =====================================================
# USER SESSION
# =====================================================

# USER-SPECIFIC DATABASE SETUP
# =====================================================

initialize_db()

# =====================================================
# LOAD USER DATASET
# =====================================================

transactions = get_transactions_for_user(user_id)

# =====================================================
# MAIN APPLICATION
# =====================================================
# 6. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
    .stApp {
        background-color: #06090F;
        color: #F1F5F9;
    }
    @media (max-width: 768px) {
        .hero-title {
            font-size: 30px !important;
        }
        .main-title {
            font-size: 24px !important;
        }
        div[data-testid="stMetric"] {
            padding: 14px !important;
            margin-bottom: 8px;
        }
        .stButton > button {
            min-height: 48px !important; /* Thumb-friendly tap targets */
            font-size: 16px !important;
        }
        /* Prevent Plotly charts from overflowing horizontally on mobile */
        .js-plotly-plot {
            max-width: 100% !important;
        }
    }
    section[data-testid="stSidebar"] {
        background-color: #0D121D;
        border-right: 1px solid #1C2434;
    }

    .main-title {
        font-size: 32px;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #FFFFFF;
        margin-bottom: 2px;
    }

    .sub-title {
        color: #94A3B8;
        font-size: 14px;
        margin-bottom: 18px;
    }

    div[data-testid="stMetric"] {
        background: #0D121D;
        border: 1px solid #1C2434;
        padding: 18px 20px;
        border-radius: 14px;
    }

    div[data-testid="stMetric"] label {
        color: #8A99B5 !important;
        font-size: 12px !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }

    /* Highlight first KPI card in emerald fintech style */
    div[data-testid="stHorizontalBlock"] > div:first-child div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #10E88A 0%, #05B869 100%);
        border: none;
    }

    div[data-testid="stHorizontalBlock"] > div:first-child div[data-testid="stMetric"] label,
    div[data-testid="stHorizontalBlock"] > div:first-child div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #04130C !important;
    }

    .finguard-card {
        background: #0D121D;
        border: 1px solid #1C2434;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #0D121D;
        border: 1px solid #1C2434;
        border-radius: 16px;
    }    .dashboard-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        margin: 4px 0 22px;
    }
    .dashboard-greeting {
        color: #F8FAFC;
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
    }
    .dashboard-kicker {
        color: #8A99B5;
        font-size: 0.88rem;
        margin-top: 4px;
    }
    .kpi-card {
        min-height: 112px;
        padding: 18px 20px;
        background: #0D121D;
        border: 1px solid #1C2434;
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
    }
    .kpi-card.net-worth {
        background: linear-gradient(135deg, #10E88A 0%, #08C878 100%);
        border-color: rgba(16, 232, 138, 0.7);
        box-shadow: 0 8px 24px rgba(16, 232, 138, 0.16);
    }
    .kpi-card.income { border-top: 3px solid #2F9BFF; }
    .kpi-card.spending { border-top: 3px solid #FB5D79; }
    .kpi-card.savings { border-top: 3px solid #B17BFF; }
    .kpi-label {
        color: #8A99B5;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 1.72rem;
        font-weight: 800;
        line-height: 1.25;
        margin-top: 8px;
    }
    .kpi-note {
        color: #8A99B5;
        font-size: 0.78rem;
        margin-top: 3px;
    }
    .net-worth .kpi-label,
    .net-worth .kpi-value,
    .net-worth .kpi-note { color: #04130C; }
    .goal-row {
        background: rgba(6, 9, 15, 0.52);
        border: 1px solid #1C2434;
        border-radius: 12px;
        padding: 13px 14px 10px;
        margin: 10px 0;
    }
    .goal-row-head,
    .transaction-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
    }
    .goal-name,
    .transaction-name {
        color: #F1F5F9;
        font-weight: 700;
    }
    .goal-amount,
    .transaction-amount {
        font-weight: 800;
        white-space: nowrap;
    }
    .goal-amount { color: #10E88A; }
    .goal-track {
        height: 8px;
        border-radius: 999px;
        background: #252D40;
        overflow: hidden;
        margin: 10px 0 5px;
    }
    .goal-fill { height: 100%; border-radius: inherit; }
    .goal-caption,
    .transaction-caption {
        color: #8A99B5;
        font-size: 0.76rem;
    }
    .transaction-row {
        padding: 12px 2px;
        border-bottom: 1px solid #1C2434;
    }
    .transaction-row:last-child { border-bottom: 0; }
    .transaction-main {
        display: flex;
        align-items: center;
        gap: 11px;
        min-width: 0;
    }
    .transaction-icon {
        display: grid;
        place-items: center;
        width: 38px;
        height: 38px;
        border-radius: 11px;
        font-size: 1.05rem;
        flex: 0 0 auto;
    }
    .transaction-amount.income { color: #10E88A; }
    .transaction-amount.expense { color: #FB5D79; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { color: #CBD5E1; }
    @media (max-width: 768px) {
        [data-testid="stVerticalBlockBorderWrapper"] {
        background: #0D121D;
        border: 1px solid #1C2434;
        border-radius: 16px;
    }    .dashboard-topbar { align-items: flex-start; flex-direction: column; }
        .dashboard-greeting { font-size: 1.35rem; }
        .kpi-card { min-height: 96px; padding: 14px; }
        .kpi-value { font-size: 1.35rem; }
    }

    .stButton > button[kind="primary"] {
        background-color: #10E88A;
        color: #04130C;
        font-weight: 700;
        border: none;
        border-radius: 10px;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #16F29A;
        color: #04130C;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("## 🛡️ FinGuard AI")

st.sidebar.caption("Personal Finance Intelligence")

st.sidebar.divider()

section = st.sidebar.radio(
    "Workspace",
    ["📊 Dashboard", "🧠 Risk Prediction"],
    label_visibility="collapsed",
    key="workspace_section",
)

if section == "📊 Dashboard":
    dashboard_pages = {
        "📅 Spending Calendar": "Spending Calendar",
        "💰 Budgets": "Budgets",
        "🔔 Recurring Payments": "Recurring Payments",
        "📈 Overview": "Overview",
        "🎯 Goals": "Goals",
        "➕ Add Transactions": "Add Transaction",
        "🧾 Transaction History": "Transaction History",
    }
    dashboard_choice = st.sidebar.radio(
        "Dashboard pages",
        list(dashboard_pages),
        label_visibility="collapsed",
        key="dashboard_page",
    )
    page = dashboard_pages[dashboard_choice]
else:
    risk_pages = {
        "📊 Analytics": "Analytics",
        "🛡️ Fraud Intelligence Center": "Fraud Intelligence Center",
        "🚨 Suspicious Activity Monitoring": "Suspicious Activity Monitoring",
        "🎣 Scam Awareness": "Scam Awareness",
        "🔍 Risk Monitoring Dashboard": "Risk Monitoring Dashboard",
    }
    risk_choice = st.sidebar.radio(
        "Risk prediction pages",
        list(risk_pages),
        label_visibility="collapsed",
        key="risk_page",
    )
    page = risk_pages[risk_choice]

st.sidebar.divider()
st.sidebar.caption(f"👋 {google_name}")


# =====================================================
if st.sidebar.button("Log out", use_container_width=True):
    st.logout()
    st.stop()

# 8. EXPENSE CATEGORY PREDICTION
# =====================================================

def predict_category(description, transaction_type):

    if category_model is None:
        return None, None

    probabilities = category_model.predict_proba(
        [description]
    )[0]

    classes = list(category_model.classes_)

    scores = dict(zip(classes, probabilities))

    if transaction_type == "expense":

        allowed_categories = [
            "Food",
            "Shopping",
            "Transportation",
            "Bills",
            "Education",
            "Healthcare",
            "Entertainment",
            "Other"
        ]

    else:

        allowed_categories = [
            "Salary",
            "Freelance",
            "Investment",
            "Other"
        ]

    available_scores = {
        category: scores[category]
        for category in allowed_categories
        if category in scores
    }

    if not available_scores:
        return None, None

    best_category = max(
        available_scores,
        key=available_scores.get
    )

    confidence = available_scores[best_category]

    return best_category, float(confidence)


def style_plotly_figure(figure):
    """Apply the shared dark emerald palette to every Plotly chart."""
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F1F5F9"),
        title_font=dict(color="#F8FAFC"),
        legend=dict(font=dict(color="#CBD5E1")),
    )
    figure.update_xaxes(
        color="#8A99B5",
        gridcolor="#1C2434",
        zerolinecolor="#1C2434",
    )
    figure.update_yaxes(
        color="#8A99B5",
        gridcolor="#1C2434",
        zerolinecolor="#1C2434",
    )
    return figure


def get_email_settings():
    try:
        settings = st.secrets.get("email", {})
    except Exception:
        settings = {}
    return {
        "smtp_host": settings.get("smtp_host", ""),
        "smtp_port": settings.get("smtp_port", 587),
        "smtp_username": settings.get("smtp_username", ""),
        "smtp_password": settings.get("smtp_password", ""),
        "from_address": settings.get("from_address", ""),
        "security": settings.get("security", "starttls"),
    }


def render_goal_alerts(notification_state):
    notifications = notification_state.get("notifications", [])
    if notifications:
        st.markdown("**Goal alerts this month**")
        for alert in notifications:
            st.warning(alert["message"])
            if alert["email_sent"]:
                st.caption("The email server accepted this alert message.")
            elif notification_state["email_configured"]:
                st.caption(
                    "Email is pending. Check Manage app → Logs if it remains pending."
                )
            else:
                st.caption(
                    "Email is pending until SMTP settings are added to Streamlit Secrets."
                )
    elif notification_state["pending_email_count"]:
        if notification_state["email_configured"]:
            st.info("A goal email is queued and will be retried.")
        else:
            st.info(
                "A goal alert is saved. Add SMTP settings in Streamlit Secrets "
                "to send it to your sign-in email."
            )


def render_transaction_statement_import(user_id, recipient, smtp_settings):
    st.divider()
    import_notice = st.session_state.pop("statement_import_notice", None)
    if import_notice:
        st.success(import_notice)
    st.subheader("📥 Import a bank statement")
    st.caption(
        "Upload a CSV, Excel workbook, or text-based PDF statement. Import uses "
        "only the transaction date and debit/credit amounts; account-holder details "
        "and narration are ignored. The file is uploaded to FinGuard for parsing, "
        "without using a third-party parser."
    )
    uploaded_statement = st.file_uploader(
        "Choose a statement file",
        type=["csv", "xlsx", "xls", "pdf"],
        key="add_transaction_statement_upload",
    )
    if uploaded_statement is None:
        return

    file_suffix = uploaded_statement.name.casefold().rsplit(".", 1)[-1]
    pdf_password = ""
    excel_password = ""
    if file_suffix == "pdf":
        pdf_password = st.text_input(
            "PDF password, if required",
            type="password",
            key="sbi_statement_pdf_password",
            help="Used to open the uploaded PDF; it is not saved with imported transactions.",
        )
    elif file_suffix in {"xlsx", "xls"}:
        excel_password = st.text_input(
            "Excel workbook password, if required",
            type="password",
            key="sbi_statement_excel_password",
            help="Used to open the workbook; it is not saved with imported transactions.",
        )

    file_bytes = uploaded_statement.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    if imported_statement_file_exists(user_id, file_hash):
        st.info("This exact statement file was already imported for your account.")
        return

    try:
        parsed_rows, rejected_count = parse_statement_file(
            uploaded_statement.name,
            file_bytes,
            pdf_password,
            excel_password,
        )
    except ValueError as error:
        st.error(str(error))
        return
    except Exception:
        if file_suffix == "pdf":
            st.error(
                "Could not read this PDF. Check its password, or use a text-based PDF. "
                "Scanned-image PDFs are not supported."
            )
        elif file_suffix in {"xlsx", "xls"}:
            st.error(
                "Could not read this Excel workbook. Check its password or upload a valid export."
            )
        else:
            st.error("Could not read this CSV file. Check that it is a valid export.")
        return

    if not parsed_rows:
        st.warning("No transaction rows were found in this statement.")
        if rejected_count:
            st.caption(f"Skipped {rejected_count} rows that could not be read as transactions.")
        return

    candidate_rows = parsed_rows

    st.write(
        f"Found **{len(parsed_rows)}** transactions · **{rejected_count}** rows skipped"
    )
    if not candidate_rows:
        st.success("All readable transactions from this statement are already imported.")
        return

    preview_df = pd.DataFrame(
        [
            {
                "Date": row["transaction_date"],
                "Debit amount": (
                    f"₹{row['amount']:,.2f}"
                    if row["transaction_type"] == "expense"
                    else ""
                ),
                "Credit amount": (
                    f"₹{row['amount']:,.2f}"
                    if row["transaction_type"] == "income"
                    else ""
                ),
            }
            for row in candidate_rows
        ]
    )
    st.dataframe(
        preview_df,
        hide_index=True,
        width="stretch",
    )
    if not st.button(
        f"Import {len(candidate_rows)} transaction(s)",
        type="primary",
        key="confirm_add_transaction_statement_import",
    ):
        return

    imported_count = 0
    for row in candidate_rows:
        clean_type = str(row["transaction_type"]).strip().casefold()
        add_transaction_for_user(
            user_id=user_id,
            transaction_date=row["transaction_date"],
            description=f"SBI {clean_type}",
            amount=float(row["amount"]),
            transaction_type=clean_type,
            category="Uncategorized",
            account_balance=None,
        )
        imported_count += 1

    mark_statement_file_imported(user_id, file_hash)

    st.session_state["statement_import_notice"] = (
        f"Imported {imported_count} transaction(s)."
    )
    evaluate_goal_notifications(user_id, recipient, smtp_settings)
    st.rerun()

# 9. LOAD TRANSACTION DATA
# =====================================================

transactions = get_transactions_for_user(user_id)

df = pd.DataFrame(transactions)
for column in (
    "id",
    "transaction_date",
    "description",
    "amount",
    "transaction_type",
    "category",
    "payment_method",
    "notes",
    "account_balance",
):
    if column not in df.columns:
        df[column] = pd.Series(dtype="object")


# =====================================================
# 10. FINANCIAL CALCULATIONS
# =====================================================

total_income = sum(
    float(row["amount"])
    for row in transactions
    if row["transaction_type"] == "income"
)

total_expenses = sum(
    float(row["amount"])
    for row in transactions
    if row["transaction_type"] == "expense"
)

net_balance = total_income - total_expenses
currency = lambda value: f"₹{float(value):,.0f}"
email_settings = get_email_settings()
goal_notification_state = evaluate_goal_notifications(
    user_id,
    google_email,
    email_settings,
)
planned_expense_reminder_state = process_planned_expense_reminders(
    user_id,
    google_email,
    email_settings,
)
if planned_expense_reminder_state["emails_sent"]:
    st.sidebar.success(
        f"Sent {planned_expense_reminder_state['emails_sent']} planned expense reminder email(s)."
    )
if planned_expense_reminder_state["email_unconfigured"]:
    st.sidebar.warning("An expense email reminder is due, but SMTP settings are not configured.")
for reminder_failure in planned_expense_reminder_state["failures"]:
    st.sidebar.error(
        f"Expense reminder email failed: {reminder_failure['diagnostic']}"
    )


def render_spending_calendar(user_id, transactions, currency, recipient):
    st.title("📅 Spending Calendar")
    st.caption("Color-coded daily activity, including expenses you have scheduled for later.")
    notice = st.session_state.pop("planned_expense_notice", None)
    if notice:
        st.success(notice)

    with st.expander("＋ Add an upcoming expense", expanded=False):
        st.caption(f"Email reminders go to your signed-in address ({recipient}) when enabled.")
        st.caption("FinGuard checks due reminders when the app runs. It may send late if you do not open the app on the reminder date.")
        if not email_settings_ready(email_settings):
            st.warning("SMTP is not configured, so email reminders will wait until valid mail settings are available.")
        with st.form("planned_expense_form", clear_on_submit=True):
            first_row = st.columns([2, 1, 1])
            with first_row[0]:
                expense_title = st.text_input("Expense name", placeholder="Phone bill")
            with first_row[1]:
                expense_amount = st.number_input("Amount (₹)", min_value=0.01, value=500.0, step=100.0)
            with first_row[2]:
                due_date = st.date_input(
                    "Due date",
                    value=date.today() + timedelta(days=1),
                    min_value=date.today(),
                )
            second_row = st.columns([1, 1, 1])
            with second_row[0]:
                expense_category = st.selectbox(
                    "Category",
                    ["Bills", "Subscriptions", "Housing", "Healthcare", "Transportation", "Education", "Other"],
                )
            with second_row[1]:
                reminder_choice = st.selectbox(
                    "Email reminder",
                    [(0, "On the due date"), (1, "1 day before"), (3, "3 days before"), (7, "7 days before")],
                    format_func=lambda choice: choice[1],
                )
            with second_row[2]:
                send_email = st.checkbox("Email me a reminder", value=True)
            add_expense = st.form_submit_button("Add to calendar", type="primary")

        if add_expense:
            try:
                add_planned_expense_for_user(
                    user_id=user_id,
                    title=expense_title,
                    amount=expense_amount,
                    due_date=due_date,
                    category=expense_category,
                    reminder_days_before=reminder_choice[0],
                    email_reminder=send_email,
                )
                st.session_state["planned_expense_notice"] = (
                    f"{expense_title.strip()} added to the calendar."
                )
                st.session_state["spending_calendar_month"] = due_date.month
                st.session_state["spending_calendar_year"] = due_date.year
                st.session_state["spending_calendar_selected_day"] = due_date
                st.rerun()
            except ValueError as error:
                st.error(str(error))

    planned_expenses = get_planned_expenses_for_user(user_id)

    dates = pd.to_datetime(
        [row.get("transaction_date") for row in transactions], errors="coerce"
    )
    valid_dates = dates.dropna()
    available_years = [date.today().year]
    if not valid_dates.empty:
        available_years.extend(int(year) for year in valid_dates.year.unique())
    available_years.extend(
        date.fromisoformat(item["due_date"]).year for item in planned_expenses
    )
    first_year = min(available_years)
    last_year = max(available_years)
    years = list(range(max(first_year, last_year - 8), last_year + 1))
    default_year = date.today().year if date.today().year in years else years[-1]
    month_col, year_col = st.columns([1, 1])
    with month_col:
        selected_month = st.selectbox(
            "Month", list(range(1, 13)), index=date.today().month - 1,
            format_func=lambda month_number: calendar.month_name[month_number],
            key="spending_calendar_month",
        )
    with year_col:
        selected_year = st.selectbox(
            "Year", years, index=years.index(default_year),
            key="spending_calendar_year",
        )

    month_start = date(selected_year, selected_month, 1)
    month_end = date(selected_year, selected_month, calendar.monthrange(selected_year, selected_month)[1])
    month_rows = []
    daily_totals = {}
    planned_by_day = {}
    for planned in planned_expenses:
        planned_date = date.fromisoformat(planned["due_date"])
        if planned_date.year == selected_year and planned_date.month == selected_month:
            planned_by_day.setdefault(planned_date.day, []).append(planned)
    for row in transactions:
        transaction_day = pd.to_datetime(row.get("transaction_date"), errors="coerce")
        if pd.isna(transaction_day) or transaction_day.year != selected_year or transaction_day.month != selected_month:
            continue
        row_copy = dict(row)
        row_copy["_day"] = transaction_day.date()
        row_copy["_amount"] = float(pd.to_numeric(row.get("amount"), errors="coerce") or 0)
        month_rows.append(row_copy)
        day_totals = daily_totals.setdefault(transaction_day.day, {"income": 0.0, "expense": 0.0})
        kind = str(row.get("transaction_type", "")).strip().casefold()
        if kind in day_totals:
            day_totals[kind] += row_copy["_amount"]

    total_income = sum(totals["income"] for totals in daily_totals.values())
    total_expenses = sum(totals["expense"] for totals in daily_totals.values())
    metric_cols = st.columns(3)
    metric_cols[0].metric("Income", currency(total_income))
    metric_cols[1].metric("Expenses", currency(total_expenses))
    metric_cols[2].metric("Net for month", currency(total_income - total_expenses))
    st.caption("Teal intensity shows recorded spending; amber markers show planned expenses; green shows income.")

    max_expense = max((totals["expense"] for totals in daily_totals.values()), default=0.0)
    weekdays = st.columns(7, gap="small")
    for column, weekday in zip(weekdays, ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")):
        column.markdown(f"**{weekday}**")

    for week in calendar.Calendar(firstweekday=0).monthdayscalendar(selected_year, selected_month):
        columns = st.columns(7, gap="small")
        for column, day_number in zip(columns, week):
            if day_number == 0:
                column.markdown("<div style='height:88px'></div>", unsafe_allow_html=True)
                continue
            totals = daily_totals.get(day_number, {"income": 0.0, "expense": 0.0})
            planned_on_day = planned_by_day.get(day_number, [])
            planned_total = sum(float(item["amount"]) for item in planned_on_day)
            intensity = totals["expense"] / max_expense if max_expense else 0.0
            opacity = 0.07 + intensity * 0.28 if totals["expense"] else 0.035
            planned_line = (
                f"<br><span style='font-size:11px;color:#ffd166'>📌 "
                f"{currency(planned_total)} planned</span>"
                if planned_on_day else ""
            )
            min_height = "105px" if planned_on_day else "88px"
            day_html = (
                f"<div style='min-height:{min_height};padding:8px;border-radius:12px;"
                f"border:1px solid rgba(148,163,184,.16);background:rgba(16,232,138,{opacity:.3f})'>"
                f"<strong>{day_number}</strong><br>"
                f"<span style='font-size:12px;color:#f6a6b1'>−{currency(totals['expense'])}</span><br>"
                f"<span style='font-size:12px;color:#6ee7a8'>+{currency(totals['income'])}</span>"
                f"{planned_line}</div>"
            )
            column.markdown(day_html, unsafe_allow_html=True)

    options = [month_start + timedelta(days=day_offset) for day_offset in range((month_end - month_start).days + 1)]
    default_day = date.today() if month_start <= date.today() <= month_end else month_start
    selected_day = st.selectbox(
        "Inspect transactions for a day",
        options,
        index=options.index(default_day),
        format_func=lambda selected: selected.strftime("%A, %d %B %Y"),
        key="spending_calendar_selected_day",
    )
    selected_rows = [row for row in month_rows if row["_day"] == selected_day]
    planned_selected = [
        planned for planned in planned_expenses
        if planned["due_date"] == selected_day.isoformat()
    ]
    if selected_rows:
        details = pd.DataFrame([
            {
                "Type": str(row.get("transaction_type", "")).title(),
                "Amount": currency(row["_amount"]),
                "Category": row.get("category", "Uncategorized"),
                "Description": row.get("description", ""),
            }
            for row in selected_rows
        ])
        st.dataframe(details, use_container_width=True, hide_index=True)
    else:
        st.info("No transactions recorded for this day.")
    if planned_selected:
        st.subheader("Planned expenses")
        for planned in planned_selected:
            with st.container(border=True):
                details_col, paid_col, cancel_col = st.columns([3, 1, 1])
                details_col.markdown(
                    f"**{planned['title']}** · {currency(planned['amount'])} · {planned['category']}"
                )
                reminder_label = (
                    "Email sent" if planned["email_sent_at"]
                    else (
                        "Email reminder on due date" if int(planned["reminder_days_before"]) == 0
                        else f"Email reminder {planned['reminder_days_before']} day(s) before"
                    ) if planned["email_reminder"]
                    else "No email reminder"
                )
                details_col.caption(reminder_label)
                if paid_col.button("Mark paid", key=f"planned_paid_{planned['id']}"):
                    complete_planned_expense_for_user(user_id, planned["id"], date.today())
                    st.session_state["planned_expense_notice"] = (
                        f"{planned['title']} marked paid and added to Transaction History."
                    )
                    st.rerun()
                if cancel_col.button("Cancel", key=f"planned_cancel_{planned['id']}"):
                    cancel_planned_expense_for_user(user_id, planned["id"])
                    st.session_state["planned_expense_notice"] = (
                        f"{planned['title']} removed from upcoming expenses."
                    )
                    st.rerun()


def render_budgets_page(user_id, transactions, currency):
    st.title("💰 Payday Budgets")
    st.caption("Set your pay cycle and optional category limits. The allowance starts fresh on your payday.")
    st.caption("These are tracking alerts only; FinGuard cannot lock funds or block a bank payment.")

    settings = get_budget_settings_for_user(user_id)
    with st.form("pay_cycle_settings_form"):
        setting_cols = st.columns(2)
        with setting_cols[0]:
            cycle_start_day = st.number_input(
                "Payday / cycle start day of month",
                min_value=1,
                max_value=31,
                value=int(settings["cycle_start_day"]),
                step=1,
                help="For a 29th, 30th, or 31st payday in a shorter month, the cycle begins on that month's last day.",
            )
        with setting_cols[1]:
            monthly_salary_limit = st.number_input(
                "Monthly salary limit (₹)",
                min_value=0.0,
                value=float(settings["monthly_salary_limit"]),
                step=1000.0,
                help="This is the current cycle's spending reference. Previous months' savings are not added to it.",
            )
        saved_settings = st.form_submit_button("Save payday settings", type="primary")
    if saved_settings:
        save_budget_settings_for_user(user_id, cycle_start_day, monthly_salary_limit)
        st.success("Payday cycle settings saved.")
        st.rerun()

    cycle_start, cycle_end = pay_cycle_window(date.today(), settings["cycle_start_day"])
    cycle_last_day = cycle_end - timedelta(days=1)
    st.markdown(f"**Current cycle:** {cycle_start:%d %b %Y} – {cycle_last_day:%d %b %Y}")
    st.caption("Only expenses dated inside this cycle count against this month's allowance. Earlier savings are kept outside this budget calculation.")

    category_spend = {}
    for row in transactions:
        if str(row.get("transaction_type", "")).strip().casefold() != "expense":
            continue
        transaction_day = pd.to_datetime(row.get("transaction_date"), errors="coerce")
        if pd.isna(transaction_day) or not (cycle_start <= transaction_day.date() < cycle_end):
            continue
        amount = float(pd.to_numeric(row.get("amount"), errors="coerce") or 0)
        category = str(row.get("category") or "Uncategorized").strip() or "Uncategorized"
        category_spend[category] = category_spend.get(category, 0.0) + amount

    spent = sum(category_spend.values())
    monthly_salary_limit = float(settings["monthly_salary_limit"])
    summary_cols = st.columns(3)
    summary_cols[0].metric("Cycle salary limit", currency(monthly_salary_limit) if monthly_salary_limit else "Not set")
    summary_cols[1].metric("Spent this cycle", currency(spent))
    remaining = monthly_salary_limit - spent if monthly_salary_limit else None
    summary_cols[2].metric("Salary limit remaining", currency(remaining) if remaining is not None else "—")
    if monthly_salary_limit and spent > monthly_salary_limit:
        st.error(f"Spending is {currency(spent - monthly_salary_limit)} above this cycle's salary limit. Previous savings are excluded from this comparison.")
    elif monthly_salary_limit and spent >= monthly_salary_limit * 0.8:
        st.warning("You have used at least 80% of this cycle's salary limit.")
    elif not monthly_salary_limit:
        st.info("Add a monthly salary limit above to turn on overall overspending alerts.")

    st.subheader("Category limits")
    budgets = get_category_budgets_for_user(user_id)
    expense_categories = {
        str(row.get("category") or "Uncategorized").strip() or "Uncategorized"
        for row in transactions
        if str(row.get("transaction_type", "")).strip().casefold() == "expense"
    }
    category_choices = sorted(expense_categories | {item["category"] for item in budgets} | {
        "Food", "Shopping", "Transportation", "Bills", "Education",
        "Healthcare", "Entertainment", "Uncategorized", "Other",
    }, key=str.casefold)
    with st.form("category_budget_form"):
        category_col, amount_col = st.columns([1, 1])
        with category_col:
            selected_category = st.selectbox("Category", category_choices)
        with amount_col:
            category_limit = st.number_input("Monthly limit (₹)", min_value=1.0, value=1000.0, step=100.0)
        save_category = st.form_submit_button("Save category limit", type="primary")
    if save_category:
        save_category_budget_for_user(user_id, selected_category, category_limit)
        st.success(f"{selected_category} limit saved.")
        st.rerun()

    if not budgets:
        st.info("Set a category limit to see its progress and overspending alerts here.")
    else:
        if monthly_salary_limit and sum(float(item["monthly_limit"]) for item in budgets) > monthly_salary_limit:
            st.caption("Your category limits add up to more than your overall salary limit.")
        budget_columns = st.columns(2)
        for index, item in enumerate(budgets):
            category = item["category"]
            limit = float(item["monthly_limit"])
            category_amount = category_spend.get(category, 0.0)
            ratio = category_amount / limit if limit else 0.0
            with budget_columns[index % 2]:
                with st.container(border=True):
                    title_col, remove_col = st.columns([4, 1])
                    title_col.markdown(f"**{category}**")
                    if remove_col.button("Remove", key=f"remove_budget_{index}"):
                        delete_category_budget_for_user(user_id, category)
                        st.rerun()
                    st.progress(min(ratio, 1.0))
                    st.caption(f"{currency(category_amount)} of {currency(limit)} used")
                    if ratio > 1:
                        st.error(f"Over this category limit by {currency(category_amount - limit)}.")
                    elif ratio >= 0.8:
                        st.warning("Close to this category limit.")
                    else:
                        st.caption(f"{currency(limit - category_amount)} left in this category.")


def render_recurring_payments(transactions, currency):
    st.title("🔔 Recurring Payment Reminders")
    st.caption("Estimated from repeated transactions with a similar amount and timing. Check each reminder against your actual bills.")
    reminders = find_recurring_expenses(transactions, date.today())
    if not reminders:
        st.info("No likely weekly or monthly payments found yet. Repeated expenses with similar amounts help create estimates.")
        return

    today = date.today()
    for reminder in reminders:
        due = reminder["next_expected"]
        days_until = (due - today).days
        with st.container(border=True):
            left, middle, right = st.columns([2, 2, 1])
            left.markdown(f"**{reminder['merchant']}**")
            left.caption(f"Likely {reminder['frequency'].lower()} payment · {reminder['occurrences']} matching transactions")
            middle.markdown(f"Typical amount: **{currency(reminder['typical_amount'])}**")
            middle.caption(f"Last seen {reminder['last_seen']:%d %b %Y}")
            right.markdown(f"**{due:%d %b}**")
            if days_until < 0:
                right.caption("Estimated date passed")
            elif days_until == 0:
                right.caption("Estimated for today")
            else:
                right.caption(f"About {days_until} days away")


def render_overview_budget_alert(user_id, transactions, currency):
    settings = get_budget_settings_for_user(user_id)
    cycle_start, cycle_end = pay_cycle_window(date.today(), settings["cycle_start_day"])
    spend_by_category = {}
    for row in transactions:
        if str(row.get("transaction_type", "")).strip().casefold() != "expense":
            continue
        transaction_day = pd.to_datetime(row.get("transaction_date"), errors="coerce")
        if pd.isna(transaction_day) or not (cycle_start <= transaction_day.date() < cycle_end):
            continue
        amount = float(pd.to_numeric(row.get("amount"), errors="coerce") or 0)
        category = str(row.get("category") or "Uncategorized").strip() or "Uncategorized"
        spend_by_category[category] = spend_by_category.get(category, 0.0) + amount

    total_spent = sum(spend_by_category.values())
    salary_limit = float(settings["monthly_salary_limit"])
    budget_alerts = []
    for budget in get_category_budgets_for_user(user_id):
        category = budget["category"]
        amount = spend_by_category.get(category, 0.0)
        limit = float(budget["monthly_limit"])
        if amount > limit:
            budget_alerts.append(f"{category}: over by {currency(amount - limit)}")

    if salary_limit and total_spent > salary_limit:
        st.error(
            f"Pay-cycle alert: spending is {currency(total_spent - salary_limit)} over "
            f"your salary limit ({currency(total_spent)} of {currency(salary_limit)}). "
            "Previous-cycle savings are excluded."
        )
    elif salary_limit and total_spent >= salary_limit * 0.8:
        st.warning(f"Pay-cycle alert: {currency(total_spent)} of {currency(salary_limit)} used so far.")
    elif not salary_limit and not get_category_budgets_for_user(user_id):
        st.caption("Set a salary limit and payday to see pay-cycle alerts on the Overview page.")

    if budget_alerts:
        st.warning("Category budget alert: " + "; ".join(budget_alerts[:3]) + ".")


# =====================================================
# 11. OVERVIEW PAGE
# =====================================================

if page == "Overview":
    first_name_parts = str(google_name).strip().split()
    first_name = html.escape(first_name_parts[0] if first_name_parts else "there")
    heading_col, range_col = st.columns([2.1, 3.1])
    with heading_col:
        st.markdown(
            f'<div class="dashboard-greeting">Good morning, {first_name} 👋</div>'
            '<div class="dashboard-kicker">Your money, made easier to understand.</div>',
            unsafe_allow_html=True,
        )
    with range_col:
        selected_range = st.radio(
            "Dashboard time range",
            ["1W", "1M", "3M", "1Y", "T", "Custom"],
            index=2,
            horizontal=True,
            label_visibility="collapsed",
            help="T shows all recorded transactions. Custom lets you choose From and To dates.",
            key="dashboard_time_range",
        )

    today = pd.Timestamp(date.today()).normalize()
    custom_range_valid = True
    if selected_range == "Custom":
        from_col, to_col = st.columns(2)
        with from_col:
            from_date = st.date_input(
                "From",
                value=(today - pd.Timedelta(days=30)).date(),
                key="dashboard_from_date",
            )
        with to_col:
            to_date = st.date_input(
                "To",
                value=today.date(),
                key="dashboard_to_date",
            )
        custom_range_valid = from_date <= to_date
        if not custom_range_valid:
            st.error("The From date must be on or before the To date.")
        range_start = pd.Timestamp(from_date).normalize()
        range_end = pd.Timestamp(to_date).normalize() + pd.Timedelta(days=1)
        range_caption = f"{from_date:%b %d, %Y} – {to_date:%b %d, %Y}"
    elif selected_range == "T":
        range_start = pd.Timestamp("1900-01-01")
        range_end = today + pd.Timedelta(days=1)
        range_caption = "All time"
    elif selected_range == "1W":
        range_start = today - pd.Timedelta(days=6)
        range_end = today + pd.Timedelta(days=1)
        range_caption = "Last 1W"
    else:
        range_months = {"1M": 1, "3M": 3, "1Y": 12}
        range_start = today - pd.DateOffset(months=range_months[selected_range])
        range_end = today + pd.Timedelta(days=1)
        range_caption = f"Last {selected_range}"

    chart_df = df.copy()
    if not chart_df.empty:
        chart_df["amount"] = pd.to_numeric(
            chart_df["amount"], errors="coerce"
        ).fillna(0.0)
        chart_df["transaction_date"] = pd.to_datetime(
            chart_df["transaction_date"], errors="coerce"
        )
        chart_df["transaction_type"] = (
            chart_df["transaction_type"].astype(str).str.strip().str.casefold()
        )
        if custom_range_valid:
            period_df = chart_df.loc[
                chart_df["transaction_date"].ge(range_start)
                & chart_df["transaction_date"].lt(range_end)
            ].copy()
        else:
            period_df = chart_df.iloc[0:0].copy()
    else:
        period_df = chart_df.copy()

    period_income = (
        period_df.loc[period_df["transaction_type"].eq("income"), "amount"].sum()
        if not period_df.empty else 0.0
    )
    period_expenses = (
        period_df.loc[period_df["transaction_type"].eq("expense"), "amount"].sum()
        if not period_df.empty else 0.0
    )
    period_savings_rate = (
        (period_income - period_expenses) / period_income * 100
        if period_income > 0 else 0.0
    )
    metric_cards = [
        ("💎 NET WORTH", currency(net_balance), "All-time income less expenses", "net-worth"),
        (f"💵 INCOME · {selected_range}", currency(period_income), "Money received in this range", "income"),
        (f"🛍️ TOTAL SPENT · {selected_range}", currency(period_expenses), "Expenses in this range", "spending"),
        ("🌱 SAVINGS RATE", f"{period_savings_rate:.1f}%", "For the selected range", "savings"),
    ]
    metric_columns = st.columns(4)
    for column, (label, value, note, tone) in zip(metric_columns, metric_cards):
        with column:
            st.markdown(
                f'<div class="kpi-card {tone}">'
                f'<div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{value}</div>'
                f'<div class="kpi-note">{note}</div></div>',
                unsafe_allow_html=True,
            )

    render_overview_budget_alert(user_id, transactions, currency)
    upcoming_payments = [
        item for item in find_recurring_expenses(transactions, date.today())
        if 0 <= (item["next_expected"] - date.today()).days <= 7
    ]
    if upcoming_payments:
        due_summary = ", ".join(
            f"{item['merchant']} ({currency(item['typical_amount'])}, {item['next_expected']:%d %b})"
            for item in upcoming_payments[:3]
        )
        st.info(f"Possible recurring payments coming up: {due_summary}. These dates are estimates from past transactions.")

    st.write("")
    chart_col, spending_col = st.columns([1.8, 1])
    with chart_col:
        with st.container(border=True):
            st.subheader("💸 Cash Flow Overview")
            st.caption(f"Income vs expenses · {range_caption}")
            valid_period = period_df.dropna(subset=["transaction_date"])
            if valid_period.empty:
                st.info("Add transactions in this period to see your cash flow.")
            else:
                period_days = max((range_end - range_start).days, 1)
                group_frequency = (
                    "D" if period_days <= 40
                    else "W-MON" if period_days <= 180
                    else "MS"
                )
                grouped_flow = (
                    valid_period.groupby(
                        [
                            pd.Grouper(key="transaction_date", freq=group_frequency),
                            "transaction_type",
                        ]
                    )["amount"]
                    .sum()
                    .reset_index()
                )
                cash_flow_figure = px.line(
                    grouped_flow,
                    x="transaction_date",
                    y="amount",
                    color="transaction_type",
                    markers=True,
                    line_shape="spline",
                    color_discrete_map={
                        "income": "#10E88A",
                        "expense": "#FB5D79",
                    },
                    labels={
                        "transaction_date": "Date",
                        "amount": "Amount (₹)",
                        "transaction_type": "",
                    },
                )
                cash_flow_figure.update_traces(line=dict(width=3), marker=dict(size=6))
                cash_flow_figure.update_layout(
                    height=330,
                    margin=dict(l=8, r=8, t=12, b=8),
                    hovermode="x unified",
                )
                style_plotly_figure(cash_flow_figure)
                st.plotly_chart(cash_flow_figure, use_container_width=True)

    with spending_col:
        with st.container(border=True):
            st.subheader("🎨 Spending")
            st.caption(f"By category · {range_caption}")
            expense_df = period_df.loc[
                period_df["transaction_type"].eq("expense")
            ] if not period_df.empty else period_df
            if expense_df.empty:
                st.info("Add expenses to see your category breakdown.")
            else:
                category_totals = (
                    expense_df.groupby("category", dropna=False)["amount"]
                    .sum()
                    .reset_index()
                    .sort_values("amount", ascending=False)
                )
                spending_figure = px.pie(
                    category_totals,
                    names="category",
                    values="amount",
                    hole=0.66,
                    color_discrete_sequence=[
                        "#2F9BFF", "#10E88A", "#B17BFF", "#FFC247",
                        "#FB5D79", "#3FD4D0", "#6C7CFF", "#55CFA0",
                    ],
                )
                spending_figure.update_layout(
                    height=290,
                    margin=dict(l=4, r=4, t=6, b=4),
                    showlegend=True,
                    legend=dict(orientation="h", y=-0.08),
                )
                spending_figure.add_annotation(
                    text=f"<b>{currency(period_expenses)}</b><br><sup>total spent</sup>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=15, color="#F8FAFC"),
                )
                style_plotly_figure(spending_figure)
                st.plotly_chart(spending_figure, use_container_width=True)

    recent_col, month_col = st.columns([1.05, 1])
    with recent_col:
        with st.container(border=True):
            st.subheader("🧾 Recent Transactions")
            st.caption("Your latest five transactions")
            category_look = {
                "food": ("🍜", "rgba(16, 232, 138, 0.14)"),
                "shopping": ("🛍️", "rgba(108, 124, 255, 0.18)"),
                "transportation": ("🚕", "rgba(47, 155, 255, 0.18)"),
                "bills": ("🧾", "rgba(255, 194, 71, 0.17)"),
                "education": ("📚", "rgba(177, 123, 255, 0.18)"),
                "healthcare": ("💊", "rgba(63, 212, 208, 0.17)"),
                "entertainment": ("🎵", "rgba(251, 93, 121, 0.17)"),
                "salary": ("💰", "rgba(16, 232, 138, 0.14)"),
                "freelance": ("💻", "rgba(47, 155, 255, 0.18)"),
                "investment": ("📈", "rgba(177, 123, 255, 0.18)"),
            }
            if not transactions:
                st.info("Your recent transactions will appear here.")
            else:
                for transaction in transactions[:5]:
                    transaction_type = str(transaction["transaction_type"]).casefold()
                    category = str(transaction.get("category") or "Other")
                    icon, icon_bg = category_look.get(
                        category.casefold(), ("✨", "rgba(108, 124, 255, 0.18)")
                    )
                    description = html.escape(str(transaction["description"]))
                    category_safe = html.escape(category)
                    amount = float(transaction["amount"])
                    sign = "+" if transaction_type == "income" else "−"
                    amount_class = "income" if transaction_type == "income" else "expense"
                    transaction_date = pd.to_datetime(
                        transaction["transaction_date"], errors="coerce"
                    )
                    date_label = (
                        transaction_date.strftime("%b %d, %Y")
                        if pd.notna(transaction_date) else "Date unavailable"
                    )
                    st.markdown(
                        f'<div class="transaction-row">'
                        f'<div class="transaction-main">'
                        f'<div class="transaction-icon" style="background:{icon_bg}">{icon}</div>'
                        f'<div><div class="transaction-name">{description}</div>'
                        f'<div class="transaction-caption">{html.escape(date_label)} · '
                        f'{category_safe}</div></div></div>'
                        f'<div class="transaction-amount {amount_class}">'
                        f'{sign}{currency(amount)}</div></div>',
                        unsafe_allow_html=True,
                    )

    with month_col:
        with st.container(border=True):
            st.subheader("📆 This Month")
            st.caption("Based on transactions recorded in FinGuard")
            balance_columns = st.columns(3)
            balance_columns[0].metric(
                "💵 Income", currency(goal_notification_state["monthly_income"])
            )
            balance_columns[1].metric(
                "💸 Expenses", currency(goal_notification_state["monthly_expenses"])
            )
            balance_columns[2].metric(
                "🟢 Available", currency(goal_notification_state["monthly_balance"])
            )
            render_goal_alerts(goal_notification_state)

elif page == "Spending Calendar":
    render_spending_calendar(user_id, transactions, currency, google_email)

elif page == "Budgets":
    render_budgets_page(user_id, transactions, currency)

elif page == "Recurring Payments":
    render_recurring_payments(transactions, currency)

elif page == "Goals":
    st.title("🎯 Goal-Based Plan")
    st.write(
        "Choose a monthly or yearly savings target. FinGuard checks your "
        "recorded income and expenses as they change."
    )

    render_goal_alerts(goal_notification_state)

    with st.expander("Test goal email delivery", expanded=False):
        st.caption(
            "Goal alerts also appear on this page. Email delivery is sent separately."
        )
        st.caption(
            f"This sends a test message to your signed-in address: {google_email}"
        )
        if not email_settings_ready(email_settings):
            st.info(
                "SMTP settings are incomplete. Add smtp_host, smtp_username, "
                "and smtp_password in Streamlit Secrets first."
            )
        elif st.button("Send test email", key="send_goal_email_test"):
            sent, diagnostic = send_email_notification_detailed(
                email_settings,
                google_email,
                "FinGuard AI email test",
                "This test confirms the app can send goal notification emails.",
            )
            if sent:
                st.success("The email server accepted the test message.")
            else:
                st.error(f"The test email could not be sent. {diagnostic}")

    monthly_income = goal_notification_state["monthly_income"]
    monthly_expenses = goal_notification_state["monthly_expenses"]
    monthly_balance = goal_notification_state["monthly_balance"]
    with st.container(border=True):
        st.subheader("📊 This Month's Balance")
        st.caption("Income and spending from transactions recorded this month")
        balance_columns = st.columns(3)
        balance_columns[0].metric("💵 Income", currency(monthly_income))
        balance_columns[1].metric("💸 Expenses", currency(monthly_expenses))
        balance_columns[2].metric("🟢 Available", currency(monthly_balance))

    goals = get_savings_goals_for_user(user_id)
    monthly_target_total = sum(
        float(goal["target_amount"])
        if goal["goal_period"] == "monthly"
        else float(goal["target_amount"]) / 12
        for goal in goals
    )
    annual_target_total = sum(
        float(goal["target_amount"]) * 12
        if goal["goal_period"] == "monthly"
        else float(goal["target_amount"])
        for goal in goals
    )
    total_columns = st.columns(2)
    with total_columns[0]:
        st.markdown(
            '<div class="kpi-card income"><div class="kpi-label">🎯 TOTAL TO SAVE EACH MONTH</div>'
            f'<div class="kpi-value">{currency(monthly_target_total)}</div>'
            '<div class="kpi-note">Combined monthly pace for all goals</div></div>',
            unsafe_allow_html=True,
        )
    with total_columns[1]:
        st.markdown(
            '<div class="kpi-card savings"><div class="kpi-label">🗓️ TOTAL TO SAVE EACH YEAR</div>'
            f'<div class="kpi-value">{currency(annual_target_total)}</div>'
            '<div class="kpi-note">Combined yearly target for all goals</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Your Goals")
    with st.expander("＋ Add a goal", expanded=False):
        goal_period_label = st.radio(
            "Goal period",
            ["Monthly", "Yearly"],
            horizontal=True,
            key="new_goal_period",
        )
        if goal_period_label == "Yearly":
            st.caption("The yearly target is divided by 12 to calculate your monthly savings amount.")
        with st.form("add_savings_goal_form", clear_on_submit=True):
            goal_name = st.text_input("Goal name", placeholder="New laptop")
            goal_icons = {
                "🏠 Home": "🏠",
                "✈️ Travel": "✈️",
                "🚗 Vehicle": "🚗",
                "📚 Education": "📚",
                "💼 Investment": "💼",
                "🎯 Other": "🎯",
            }
            goal_icon_label = st.selectbox("Goal icon", list(goal_icons))
            target_amount = st.number_input(
                "Amount to save for this period (₹)",
                min_value=1.0,
                value=120000.0 if goal_period_label == "Yearly" else 10000.0,
                step=500.0,
            )
            create_goal = st.form_submit_button(
                "Create goal", type="primary", use_container_width=True
            )
        if create_goal:
            try:
                add_savings_goal_for_user(
                    user_id=user_id,
                    name=goal_name,
                    icon=goal_icons[goal_icon_label],
                    goal_period=goal_period_label.casefold(),
                    target_amount=target_amount,
                )
                st.success(f"{goal_period_label} goal created.")
                st.rerun()
            except (TypeError, ValueError) as error:
                st.error(str(error))

    if not goals:
        st.info("Add your first goal to see its monthly and yearly savings plan.")
    else:
        goal_colors = ["#10E88A", "#2F9BFF", "#B17BFF", "#FFC247", "#FB5D79"]
        goal_columns = st.columns(2)
        for goal_index, goal in enumerate(goals):
            goal_period = str(goal["goal_period"]).casefold()
            target = float(goal["target_amount"])
            monthly_target = target / 12 if goal_period == "yearly" else target
            annual_target = target if goal_period == "yearly" else target * 12
            progress = min(max(monthly_balance / monthly_target * 100, 0), 100)
            color = goal_colors[goal_index % len(goal_colors)]
            goal_name_safe = html.escape(str(goal["name"]))
            goal_icon_safe = html.escape(str(goal.get("icon", "🎯")))
            period_name = "Yearly" if goal_period == "yearly" else "Monthly"
            period_target = f"{currency(target)} / year" if goal_period == "yearly" else f"{currency(target)} / month"
            with goal_columns[goal_index % 2]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="goal-row-head"><span class="goal-name">'
                        f'{goal_icon_safe} {goal_name_safe}</span>'
                        f'<span class="goal-amount">{period_name}</span></div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Goal: {period_target}")
                    st.markdown(
                        f'<div class="goal-row"><div class="goal-caption">'
                        f'Monthly savings amount: <b>{currency(monthly_target)}</b><br>'
                        f'Yearly savings amount: <b>{currency(annual_target)}</b><br>'
                        f'Available this month: <b>{currency(max(monthly_balance, 0))}</b>'
                        f'</div><div class="goal-track"><div class="goal-fill" '
                        f'style="width:{progress:.1f}%;background:{color}"></div></div>'
                        f'<div class="goal-caption">{progress:.0f}% of this month\'s target</div></div>',
                        unsafe_allow_html=True,
                    )
                    spending_limit = max(monthly_income - monthly_target, 0)
                    st.caption(
                        f"Planned monthly spending: up to {currency(spending_limit)} "
                        "to keep this savings pace."
                    )
# 12. ADD TRANSACTION PAGE
# =====================================================

elif page == "Add Transaction":

    st.title("➕ Add New Transaction")

    st.write(
        "Enter your financial transaction. "
        "FinGuard AI can automatically suggest a category."
    )

    if category_model is None:

        st.warning(
            "The ML category model is unavailable. Built-in keyword examples "
            "can still categorize common transactions; other entries can be "
            "assigned manually."
        )

    with st.form(
        "transaction_form",
        clear_on_submit=True
    ):

        transaction_type = st.selectbox(
            "Transaction Type",
            ["expense", "income"],
            format_func=lambda value: value.title()
        )

        description = st.text_input(
            "Description",
            placeholder="Example: Swiggy dinner"
        )

        amount = st.number_input(
            "Amount (₹)",
            min_value=0.01,
            value=100.00,
            step=100.00
        )

        transaction_date = st.date_input(
            "Transaction Date",
            value=date.today()
        )

        category_options = [
            "Auto-detect with AI",
            "Uncategorized",
            "Food",
            "Shopping",
            "Transportation",
            "Bills",
            "Education",
            "Healthcare",
            "Entertainment",
            "Salary",
            "Freelance",
            "Investment",
            "Other"
        ]

        category = st.selectbox(
            "Category",
            category_options
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Not specified",
                "UPI",
                "Cash",
                "Debit Card",
                "Credit Card",
                "Bank Transfer",
                "Other"
            ]
        )

        notes = st.text_area(
            "Notes (Optional)",
            placeholder="Additional transaction information..."
        )

        submitted = st.form_submit_button(
            "Add Transaction",
            use_container_width=True
        )

    if submitted:

        if not description.strip():

            st.error(
                "Please enter a transaction description."
            )

        else:

            rule_category = smart_categorize(description)
            final_category = category
            model_confidence = None
            category_suggested = False

            if category == "Auto-detect with AI":

                if rule_category != "Uncategorized":
                    final_category = rule_category
                    category_suggested = True
                else:
                    predicted_category, model_confidence = predict_category(
                        description,
                        transaction_type
                    )
                    if predicted_category is not None:
                        final_category = predicted_category
                        category_suggested = True
                    else:
                        final_category = "Uncategorized"

            if (
                category != "Auto-detect with AI"
                or category_suggested
                or final_category == "Uncategorized"
            ):

                try:

                    transaction_id = add_transaction_for_user(
                        user_id=user_id,
                        transaction_date=transaction_date.isoformat(),
                        description=description,
                        amount=amount,
                        transaction_type=transaction_type,
                        category=final_category,
                        payment_method=(
                            None
                            if payment_method == "Not specified"
                            else payment_method
                        ),
                        notes=notes.strip() or None
                    )

                    st.success(
                        f"Transaction #{transaction_id} saved successfully!"
                    )

                    goal_notification_state = evaluate_goal_notifications(
                        user_id, google_email, email_settings
                    )
                    render_goal_alerts(goal_notification_state)

                    if category_suggested:
                        st.info(f"Suggested category: {final_category}")
                        if model_confidence is not None:
                            st.caption(
                                f"ML model score: {model_confidence:.1%}. "
                                "This score is not a guarantee of correctness."
                            )
                        elif rule_category == final_category:
                            st.caption(
                                "Matched using FinGuard AI's built-in "
                                "transaction examples."
                            )

                except (ValueError, TypeError) as error:

                    st.error(
                        f"Could not save transaction: {error}"
                    )


# =====================================================
    render_transaction_statement_import(user_id, google_email, email_settings)

# 13. TRANSACTION HISTORY
# =====================================================

elif page == "Transaction History":

    st.title("🧾 Transaction History")

    st.write(
        "View and manage your saved transactions."
    )

    if df.empty:

        st.info(
            "No transactions have been recorded yet."
        )

    else:

        display_df = df.copy()

        display_df["amount"] = display_df["amount"].map(
            lambda value: f"₹{value:,.2f}"
        )
        display_df["notes"] = display_df.get(
            "notes",
            pd.Series(index=display_df.index, dtype="object"),
        ).fillna("")
        st.dataframe(
            display_df[
                [
                    "id",
                    "transaction_date",
                    "description",
                    "amount",
                    "transaction_type",
                    "category",
                    "payment_method",
                    "notes",
                ]
            ],
            hide_index=True,
            use_container_width=True
        )
        # --- CSV EXPORT (SCOPED TO CURRENT USER) ---
        export_df = pd.DataFrame(transactions)
        csv_bytes = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download my transactions (CSV)",
            data=csv_bytes,
            file_name="my_finguard_transactions.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("Edit a Transaction")

        tx_by_label = {
            f"#{row['id']} - {row['description']} (₹{row['amount']:,.2f})": row
            for row in transactions
        }
        selected_edit_label = st.selectbox(
            "Select transaction to edit",
            list(tx_by_label.keys()),
            key="edit_tx_select",
        )
        selected_tx = tx_by_label[selected_edit_label]

        with st.form("edit_transaction_form"):
            edit_date = st.date_input(
                "Date",
                value=pd.to_datetime(selected_tx["transaction_date"]).date(),
            )
            edit_description = st.text_input(
                "Description",
                value=selected_tx["description"],
            )
            edit_amount = st.number_input(
                "Amount (₹)",
                min_value=0.01,
                value=float(selected_tx["amount"]),
                step=1.0,
            )

            type_options = ["expense", "income"]
            current_type = str(selected_tx["transaction_type"]).strip().lower()
            type_index = (
                type_options.index(current_type)
                if current_type in type_options
                else 0
            )
            edit_type = st.selectbox(
                "Transaction Type",
                type_options,
                index=type_index,
            )

            edit_category = st.text_input(
                "Category",
                value=selected_tx["category"],
            )
            edit_payment = st.text_input(
                "Payment Method",
                value=selected_tx["payment_method"],
            )
            edit_notes = st.text_area(
                "Notes",
                value=selected_tx.get("notes") or "",
            )

            submitted = st.form_submit_button("Save Changes")

        if submitted:
            if not edit_description.strip():
                st.error("Description cannot be empty.")
            else:
                try:
                    updated = update_transaction_for_user(
                        user_id,
                        selected_tx["id"],
                        str(edit_date),
                        edit_description.strip(),
                        edit_amount,
                        edit_type,
                        edit_category.strip(),
                        edit_payment.strip(),
                        edit_notes.strip(),
                    )
                    if updated:
                        st.success("Transaction updated successfully!")
                        st.rerun()
                    else:
                        st.error("Transaction could not be found.")
                except ValueError as err:
                    st.error(str(err))

        st.divider()

        st.subheader("Delete a Transaction")

        options = {
            (
                f"#{row['id']} - {row['description']} "
                f"(₹{row['amount']:,.2f})"
            ): row["id"]
            for row in transactions
        }

        selected = st.selectbox(
            "Select transaction",
            list(options.keys())
        )

        if st.button("Delete Selected Transaction"):

            deleted = delete_transaction_for_user(
                user_id,
                options[selected]
            )

            if deleted:

                st.success(
                    "Transaction deleted successfully!"
                )

                st.rerun()

            else:

                st.error(
                    "Transaction could not be found."
                )


# =====================================================
# 14. FRAUD INTELLIGENCE CENTER
# =====================================================

elif page == "Fraud Intelligence Center":

    st.title("🛡️ Fraud Intelligence Center")

    st.write(
        "Analyze transaction characteristics using "
        "our trained machine-learning models."
    )

    st.warning(
        "Experimental demonstration using synthetic PaySim data. "
        "Results are not proof of fraud or legitimacy and must "
        "not be used to make real payment decisions."
    )

    st.divider()

    st.subheader("Analyze a Transaction")

    st.write(
        "Enter the transaction information below."
    )

    if fraud_model_artifact is None:

        st.error(
            "Random Forest model not found. "
            "Run python src/train_fraud_random_forest.py"
        )

    else:

        with st.form("fraud_analysis_form"):

            transaction_type = st.selectbox(
                "Transaction Type",
                ["TRANSFER", "CASH_OUT"]
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.01,
                value=1000.00,
                step=100.00
            )

            oldbalance_org = st.number_input(
                "Sender Balance Before Transaction",
                min_value=0.0,
                value=5000.00,
                step=100.00
            )

            oldbalance_dest = st.number_input(
                "Recipient Balance Before Transaction",
                min_value=0.0,
                value=2000.00,
                step=100.00
            )

            analyze = st.form_submit_button(
                "Analyze Transaction",
                use_container_width=True
            )

        if analyze:

            try:

                # --------------------------------
                # PREPARE FEATURES
                # --------------------------------

                fraud_features = create_fraud_features(
                    transaction_type=transaction_type,
                    amount=amount,
                    oldbalance_org=oldbalance_org,
                    oldbalance_dest=oldbalance_dest
                )

                # --------------------------------
                # RANDOM FOREST PREDICTION
                # --------------------------------

                fraud_model = fraud_model_artifact["model"]

                fraud_threshold = float(
                    fraud_model_artifact["threshold"]
                )

                expected_fraud_features = (
                    fraud_model_artifact.get("features")
                )

                if (
                    expected_fraud_features is not None
                    and list(fraud_features.columns)
                    != list(expected_fraud_features)
                ):

                    raise ValueError(
                        "Random Forest feature mismatch."
                    )

                fraud_score = float(
                    fraud_model.predict_proba(
                        fraud_features
                    )[0][1]
                )

                fraud_flagged = (
                    fraud_score >= fraud_threshold
                )

                # --------------------------------
                # ISOLATION FOREST PREDICTION
                # --------------------------------

                anomaly_score = None
                anomaly_threshold = None
                anomaly_flagged = None

                if isolation_model_artifact is not None:

                    isolation_model = (
                        isolation_model_artifact["model"]
                    )

                    anomaly_threshold = float(
                        isolation_model_artifact["threshold"]
                    )

                    expected_anomaly_features = (
                        isolation_model_artifact.get("features")
                    )

                    if (
                        expected_anomaly_features is not None
                        and list(fraud_features.columns)
                        != list(expected_anomaly_features)
                    ):

                        raise ValueError(
                            "Isolation Forest feature mismatch."
                        )

                    anomaly_score = float(
                        -isolation_model.score_samples(
                            fraud_features
                        )[0]
                    )

                    anomaly_flagged = (
                        anomaly_score >= anomaly_threshold
                    )
                # ---------------------------------------
                # SAVE FRAUD ASSESSMENT
                # ---------------------------------------

                assessment_id = save_fraud_assessment_for_user(
                    user_id=user_id,
                    transaction_type=transaction_type,
                    amount=amount,
                    fraud_score=fraud_score,
                    fraud_threshold=fraud_threshold,
                    fraud_flagged=fraud_flagged,
                    anomaly_score=anomaly_score,
                    anomaly_threshold=anomaly_threshold,
                    anomaly_flagged=anomaly_flagged
                )

                st.caption(
                    f"Assessment #{assessment_id} saved to database."
                )
                # =================================
                # DISPLAY RESULTS
                # =================================

                st.divider()

                st.subheader("Fraud Intelligence Results")

                # --------------------------------
                # MODEL 1: RANDOM FOREST
                # --------------------------------

                st.markdown(
                    "### 1. AI Fraud Detection"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Random Forest Score",
                    f"{fraud_score:.2%}"
                )

                col2.metric(
                    "Alert Threshold",
                    f"{fraud_threshold:.2%}"
                )

                st.progress(
                    min(max(fraud_score, 0.0), 1.0)
                )

                if fraud_flagged:

                    st.error(
                        "Potentially Suspicious Transaction"
                    )

                    st.write(
                        "The Random Forest model score crossed "
                        "its configured alert threshold."
                    )

                else:

                    st.success(
                        "Below Random Forest Alert Threshold"
                    )

                    st.write(
                        "The transaction did not cross the "
                        "configured fraud alert threshold."
                    )

                # --------------------------------
                # MODEL 2: ISOLATION FOREST
                # --------------------------------

                st.divider()

                st.markdown(
                    "### 2. Unusual Transaction Detection"
                )

                if isolation_model_artifact is None:

                    st.warning(
                        "Isolation Forest model is unavailable."
                    )

                else:

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Anomaly Score",
                        f"{anomaly_score:.6f}"
                    )

                    col2.metric(
                        "Anomaly Threshold",
                        f"{anomaly_threshold:.6f}"
                    )

                    if anomaly_flagged:

                        st.warning(
                            "Unusual Transaction Pattern Detected"
                        )

                        st.write(
                            "Isolation Forest considers this "
                            "transaction unusual compared with "
                            "patterns learned during training."
                        )

                    else:

                        st.info(
                            "No Anomaly Above Configured Threshold"
                        )

                        st.write(
                            "The transaction did not cross the "
                            "configured anomaly threshold."
                        )

                # --------------------------------
                # COMBINED FINDINGS
                # --------------------------------

                st.divider()

                st.markdown(
                    "### 3. Combined Findings"
                )

                if anomaly_flagged is None:

                    st.info(
                        "Only Random Forest results are available."
                    )

                elif fraud_flagged and anomaly_flagged:

                    st.error(
                        "Both models generated alerts. "
                        "Further review is recommended."
                    )

                elif fraud_flagged:

                    st.warning(
                        "Random Forest generated an alert, "
                        "but Isolation Forest did not."
                    )

                elif anomaly_flagged:

                    st.warning(
                        "Isolation Forest detected an unusual "
                        "pattern, but Random Forest did not "
                        "cross its fraud alert threshold."
                    )

                else:

                    st.success(
                        "Neither model crossed its configured "
                        "alert threshold."
                    )

                # --------------------------------
                # DISCLAIMER
                # --------------------------------

                st.info(
                    "These are separate experimental model outputs. "
                    "An anomaly is not necessarily fraud. Model scores "
                    "are not calibrated probabilities. The models use "
                    "synthetic PaySim data and are not connected to "
                    "real banking systems."
                )

            except (
                ValueError,
                TypeError,
                KeyError
            ) as error:

                st.error(
                    f"Transaction analysis failed: {error}"
                )
# =====================================================
# ANALYTICS PAGE
# =====================================================

elif page == "Analytics":

    st.title("📊 Personal Finance Analytics")
    st.write("Explore your cash flow, category spending, and financial trends.")

    # 1. Fetch strictly user-scoped records
    records = get_transactions_for_user(user_id)
    df_analytics = pd.DataFrame(records)

    if df_analytics.empty:
        st.info("No transaction data available yet. Add some transactions to view analytics.")
    else:
        # 2. Clean and parse data safely to avoid errors
        df_analytics["amount"] = pd.to_numeric(df_analytics["amount"], errors="coerce").fillna(0.0)
        df_analytics["transaction_date"] = pd.to_datetime(df_analytics["transaction_date"], errors="coerce")
        df_analytics["transaction_type"] = df_analytics["transaction_type"].astype(str).str.strip().str.casefold()

        # 3. Calculate headline metrics
        income = df_analytics.loc[df_analytics["transaction_type"].eq("income"), "amount"].sum()
        expenses = df_analytics.loc[df_analytics["transaction_type"].eq("expense"), "amount"].sum()
        net_savings = income - expenses
        savings_rate = (net_savings / income * 100) if income > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Income", f"₹{income:,.2f}")
        c2.metric("Total Expenses", f"₹{expenses:,.2f}")
        c3.metric("Net Savings", f"₹{net_savings:,.2f}")
        c4.metric("Savings Rate", f"{savings_rate:.1f}%")

        st.divider()

        # 4. Expenses by Category Chart
        st.subheader("Expenses by Category")
        expense_df = df_analytics[df_analytics["transaction_type"].eq("expense")]

        if expense_df.empty:
            st.info("No expense records found to generate category breakdown.")
        else:
            category_totals = (
                expense_df.groupby("category", dropna=False)["amount"]
                .sum()
                .reset_index()
                .sort_values("amount", ascending=False)
            )

            fig_cat = px.bar(
                category_totals,
                x="category",
                y="amount",
                title="Expenses by Category",
                labels={"category": "Category", "amount": "Amount (INR)"},
                color="category",
                template="plotly_dark",
                color_discrete_sequence=[
                    "#10E88A",
                    "#55CFA0",
                    "#3B8F70",
                    "#5B8DEF",
                    "#A78BFA",
                    "#F45B69",
                ],
            )
            style_plotly_figure(fig_cat)
            st.plotly_chart(fig_cat, use_container_width=True)

        # 5. Monthly Cash Flow Trend Chart
        st.subheader("Monthly Income vs Expenses")
        
        # Validating rows with real dates
        valid_dates_df = df_analytics.dropna(subset=["transaction_date"]).copy()
        
        if valid_dates_df.empty:
            st.info("No valid transaction dates available for monthly trends.")
        else:
            valid_dates_df["month"] = valid_dates_df["transaction_date"].dt.to_period("M").astype(str)
            
            monthly_df = (
                valid_dates_df.groupby(["month", "transaction_type"])["amount"]
                .sum()
                .reset_index()
            )

            fig_monthly = px.bar(
                monthly_df,
                x="month",
                y="amount",
                color="transaction_type",
                barmode="group",
                title="Monthly Cash Flow Trends",
                labels={
                    "month": "Month",
                    "amount": "Amount (INR)",
                    "transaction_type": "Type",
                },
                template="plotly_dark",
                color_discrete_map={
                    "income": "#10E88A",
                    "expense": "#F45B69",
                },
            )
            style_plotly_figure(fig_monthly)
            st.plotly_chart(fig_monthly, use_container_width=True)

# =====================================================
# SUSPICIOUS ACTIVITY MONITORING
# =====================================================

elif page == "Suspicious Activity Monitoring":

    st.title("🔍 Suspicious Activity Monitoring")

    st.write(
        "Monitor your transaction history for "
        "potentially repeated payments and unusual activity."
    )

    st.warning(
        "These are preliminary warning indicators. "
        "Matching transactions do not necessarily mean fraud."
    )
    
    # -----------------------------------------
    # DAILY TRANSACTION FREQUENCY MONITORING
    # -----------------------------------------

    st.divider()

    st.subheader("Daily Transaction Frequency")

    DAILY_ALERT_LIMIT = 5

    st.write(
        "Analyze how many transactions were recorded on each date."
    )

    daily_summary, frequency_alerts = analyze_daily_frequency(
        transactions,
        alert_limit=DAILY_ALERT_LIMIT
    )

    st.caption(
        f"Demonstration rule: {DAILY_ALERT_LIMIT} or more "
        "transactions on one date trigger a review alert."
    )

    if daily_summary.empty:

        st.info(
            "No transaction history is available for frequency analysis."
        )

    else:

        # Show latest daily activity.
        st.markdown("**Daily Activity Report**")

        st.dataframe(
            daily_summary[
                [
                    "transaction_date",
                    "transaction_count",
                    "expense_count",
                    "income_count",
                    "total_amount"
                ]
            ].head(10),
            hide_index=True,
            use_container_width=True
        )

        # Display frequency alerts.
        st.markdown("**Frequency Alerts**")

        if frequency_alerts.empty:

            st.success(
                "No date reached the configured high-frequency threshold."
            )

        else:

            st.warning(
                f"{len(frequency_alerts)} date(s) "
                "require transaction-frequency review."
            )

            st.dataframe(
                frequency_alerts[
                    [
                        "transaction_date",
                        "transaction_count",
                        "expense_count",
                        "income_count",
                        "total_amount"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

            st.info(
                "High transaction frequency does not necessarily "
                "indicate fraud. Review the transaction details."
            )


    st.divider()

    st.subheader("Duplicate Transaction Detection")

    duplicates = find_possible_duplicates(transactions)

    if duplicates.empty:

        st.success(
            "No matching duplicate transactions found."
        )

    else:

        st.warning(
            f"Found {len(duplicates)} transaction records "
            "belonging to possible duplicate groups."
        )

        st.dataframe(
            duplicates,
            hide_index=True,
            use_container_width=True
        )

        st.info(
            "Review these transactions before taking any action. "
            "The system does not automatically delete payments."
        )
    
    # -----------------------------------------
    # UNUSUAL SPENDING PATTERN DETECTION
    # -----------------------------------------

    st.divider()

    st.subheader("Unusual Spending Pattern Detection")

    st.write(
        "Compare expenses with earlier transactions "
        "in the same category."
    )

    st.caption(
        "Analysis uses the previous 90 days and requires "
        "at least five earlier transactions in the same category."
    )

    spending_report, spending_alerts = (
        analyze_unusual_spending(
            transactions,
            lookback_days=90,
            min_history=5,
            robust_z_threshold=3.5,
            fallback_multiplier=3.0
        )
    )

    if spending_report.empty:

        st.info(
            "Not enough historical spending data yet. "
            "Add at least five earlier expenses in the same "
            "category to establish a spending baseline."
        )

    else:

        st.markdown("**Spending Analysis Report**")

        st.dataframe(
            spending_report[
                [
                    "transaction_date",
                    "description",
                    "category",
                    "amount",
                    "history_count",
                    "historical_median",
                    "is_unusual"
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

        st.markdown("**Unusual Spending Alerts**")

        if spending_alerts.empty:

            st.success(
                "No unusually high expenses detected "
                "against the available historical baselines."
            )

        else:

            st.warning(
                f"{len(spending_alerts)} potentially unusual "
                "expense(s) require review."
            )

            st.dataframe(
                spending_alerts[
                    [
                        "transaction_date",
                        "description",
                        "category",
                        "amount",
                        "historical_median",
                        "robust_score",
                        "reason"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

        st.info(
            "An unusual expense is not necessarily fraudulent. "
            "This feature identifies statistical differences "
            "from previous spending patterns."
        )

    st.divider()

    st.subheader("Monitoring Summary")

    total_records = len(transactions)

    if total_records == 0:

        st.info(
            "Add some sample transactions to begin monitoring."
        )

    else:

        col1, col2 = st.columns(2)

        col1.metric(
            "Transactions Monitored",
            total_records
        )

        col2.metric(
            "Possible Duplicate Records",
            len(duplicates)
        )

# =====================================================
# RISK MONITORING DASHBOARD
# =====================================================

elif page == "Risk Monitoring Dashboard":

    st.title("🛡️ Risk Monitoring Dashboard")

    st.write(
        "A combined view of financial activity, "
        "fraud assessments and suspicious patterns."
    )

    st.caption(
        "Monitoring indicators are experimental and "
        "should be reviewed before drawing conclusions."
    )

    # ---------------------------------------
    # 1. CALCULATE MONITORING RESULTS
    # ---------------------------------------

    duplicates = find_possible_duplicates(transactions)

    daily_summary, frequency_alerts = (
        analyze_daily_frequency(
            transactions,
            alert_limit=5
        )
    )

    spending_report, spending_alerts = (
        analyze_unusual_spending(
            transactions,
            lookback_days=90,
            min_history=5,
            robust_z_threshold=3.5,
            fallback_multiplier=3.0
        )
    )

    fraud_history = get_fraud_assessments(limit=1000, user_id=user_id)

    fraud_alert_count = sum(
        int(item["fraud_flagged"])
        for item in fraud_history
    )

    anomaly_alert_count = sum(
        int(item["anomaly_flagged"] or 0)
        for item in fraud_history
    )

    # ---------------------------------------
    # 2. MAIN SUMMARY
    # ---------------------------------------

    st.subheader("Monitoring Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transactions Recorded",
        len(transactions)
    )

    col2.metric(
        "Possible Duplicate Records",
        len(duplicates)
    )

    col3.metric(
        "Frequency Alerts",
        len(frequency_alerts)
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Unusual Spending Alerts",
        len(spending_alerts)
    )

    col5.metric(
        "Fraud Model Alerts",
        fraud_alert_count
    )

    col6.metric(
        "Anomaly Model Alerts",
        anomaly_alert_count
    )

    st.divider()

    # ---------------------------------------
    # 3. DUPLICATE PAYMENT ALERTS
    # ---------------------------------------

    st.subheader("1. Duplicate Transaction Alerts")

    if duplicates.empty:

        st.success("No possible duplicates found.")

    else:

        st.warning(
            f"{len(duplicates)} transaction records "
            "belong to possible duplicate groups."
        )

        st.dataframe(
            duplicates,
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # ---------------------------------------
    # 4. FREQUENCY ALERTS
    # ---------------------------------------

    st.subheader("2. Daily Frequency Alerts")

    if frequency_alerts.empty:

        st.success("No high-frequency dates detected.")

    else:

        st.warning(
            f"{len(frequency_alerts)} date(s) require review."
        )

        st.dataframe(
            frequency_alerts,
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # ---------------------------------------
    # 5. UNUSUAL SPENDING
    # ---------------------------------------

    st.subheader("3. Unusual Spending Alerts")

    if spending_alerts.empty:

        st.success(
            "No unusual spending alerts found."
        )

    else:

        st.warning(
            f"{len(spending_alerts)} expense(s) require review."
        )

        st.dataframe(
            spending_alerts[
                [
                    "transaction_date",
                    "description",
                    "category",
                    "amount",
                    "historical_median",
                    "reason"
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # ---------------------------------------
    # 6. FRAUD ASSESSMENT HISTORY
    # ---------------------------------------

    st.subheader("4. AI Fraud Assessment History")

    if not fraud_history:

        st.info(
            "No fraud assessments saved yet. "
            "Open Fraud Intelligence Center and analyze "
            "a sample transaction to populate this section."
        )

    else:

        fraud_df = pd.DataFrame(fraud_history)

        fraud_df["fraud_result"] = fraud_df[
            "fraud_flagged"
        ].map({
            1: "Review required",
            0: "Below threshold"
        })

        fraud_df["anomaly_result"] = fraud_df[
            "anomaly_flagged"
        ].map({
            1: "Unusual",
            0: "No alert"
        }).fillna("Unavailable")

        fraud_df["fraud_score"] = (
            fraud_df["fraud_score"] * 100
        ).map(lambda value: f"{value:.2f}%")

        st.dataframe(
            fraud_df[
                [
                    "id",
                    "created_at",
                    "transaction_type",
                    "amount",
                    "fraud_score",
                    "fraud_result",
                    "anomaly_result"
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Showing the most recent 1,000 saved assessments."
        )

    st.divider()

    st.subheader("Monitoring Information")

    st.info(
        "Duplicate detection, transaction frequency and unusual "
        "spending are based on user-entered transactions. "
        "Fraud assessments come from the separate PaySim-based "
        "demonstration. These results should not be treated as "
        "confirmed fraud or financial advice."
    )
elif page == "Scam Awareness":
    st.subheader("Scam Awareness Assistant")
    st.write(
        "Paste a suspicious SMS, email, or chat message to highlight common warning signs. "
        "Do **not** paste real OTPs, UPI/card PINs, passwords, or CVVs."
    )

    sample_message = st.text_area(
        "Paste a suspicious message",
        height=140,
        placeholder="Example: Your KYC is expired. Click http://example.com immediately or your account will be blocked...",
    )

    if st.button("Check warning signs", type="primary"):
        result = analyze_scam_message(sample_message)
        st.markdown(f"**Assessment:** {result['risk_level']}")

        if result["warnings"]:
            for warning in result["warnings"]:
                st.warning(f"**{warning}:** {result['explanations'][warning]}")
        else:
            st.info("No common keyword or link patterns matched in this text.")

        st.caption(result["disclaimer"])
# =====================================================
# 15. FOOTER
# =====================================================

st.divider()

st.caption(
    "FinGuard AI | AI-Powered Personal Finance Management "
    "and Transaction Risk Monitoring"
)
