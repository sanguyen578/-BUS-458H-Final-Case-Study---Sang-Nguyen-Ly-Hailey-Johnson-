import pickle

import pandas as pd
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(page_title="Loan Approval Predictor", page_icon="💳", layout="centered")
st.title("Loan Approval Predictor")
st.write(
    "Enter an applicant's details to see their predicted approval probability "
    "at each lender and the lender with the highest expected payout."
)

# ---------- Load the trained model (must sit next to app.py in the repo) ----------
MODEL_FILE = "loan_approval_model.pkl"  # change to "my_model.pkl" if that is your file name


@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


model = load_model()

# Payout the platform earns per approved loan
PAYOUTS = {"A": 250, "B": 350, "C": 150}

# ---------- Inputs (values must match the spelling in the training data) ----------
st.header("Applicant information")
col1, col2 = st.columns(2)

with col1:
    fico = st.slider("FICO score", 300, 850, 680)
    income = st.number_input("Monthly gross income ($)", min_value=0, value=5000, step=100)
    housing = st.number_input("Monthly housing payment ($)", min_value=0, value=1200, step=50)
    requested = st.number_input("Requested loan amount ($)", min_value=0, value=30000, step=1000)

with col2:
    reason = st.selectbox(
        "Loan reason",
        ["Debt Conslidation", "Cover an Unexpected Cost", "Credit Card Refinancing",
         "Major Purchase", "Home Improvement", "Other"],
    )
    emp_status = st.selectbox("Employment status", ["full_time", "part_time", "unemployed"])
    emp_sector = st.selectbox(
        "Employment sector",
        ["information_technology", "health_care", "real_estate", "financials",
         "consumer_staples", "industrials", "materials", "communication_services",
         "energy", "utilities", "consumer_discretionary", "Unknown"],
    )
    bankrupt = st.radio("Ever bankrupt or foreclosed?", ["No", "Yes"], horizontal=True)

threshold = st.slider("Approval cutoff (probability)", 0.05, 0.95, 0.50, 0.05)


def build_row(lender: str) -> pd.DataFrame:
    """One applicant as a one-row DataFrame, encoded to match the model's training columns."""
    raw = pd.DataFrame([{
        "Reason": reason,
        "Requested_Loan_Amount": requested,
        "FICO_score": fico,
        "Employment_Status": emp_status,
        "Employment_Sector": emp_sector,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": 1 if bankrupt == "Yes" else 0,
        "Lender": lender,
    }])
    encoded = pd.get_dummies(raw)
    # Add any dummy columns the model expects but this row lacks, in the same order
    return encoded.reindex(columns=model.feature_names_in_, fill_value=0)


# ---------- Predict ----------
if st.button("Predict", type="primary"):
    rows = []
    for lender, payout in PAYOUTS.items():
        prob = model.predict_proba(build_row(lender))[0, 1]
        rows.append({
            "Lender": lender,
            "Approval probability": prob,
            "Payout if approved ($)": payout,
            "Expected payout ($)": prob * payout,
        })
    results = pd.DataFrame(rows)
    best = results.loc[results["Expected payout ($)"].idxmax()]

    st.header("Result")
    if best["Approval probability"] >= threshold:
        st.success(
            f"Likely APPROVED. Route to Lender {best['Lender']} "
            f"(approval probability {best['Approval probability']:.1%}, "
            f"expected payout ${best['Expected payout ($)']:.2f})."
        )
    else:
        st.error(
            f"Likely DENIED at every lender (best probability "
            f"{results['Approval probability'].max():.1%} is below the {threshold:.0%} cutoff). "
            "Do not route this application."
        )

    st.dataframe(
        results.style.format({
            "Approval probability": "{:.1%}",
            "Payout if approved ($)": "${:,.0f}",
            "Expected payout ($)": "${:,.2f}",
        }),
        hide_index=True,
        width="stretch",
    )
