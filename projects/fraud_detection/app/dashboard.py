"""Streamlit dashboard for fraud model results and API predictions."""

import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.json"

st.set_page_config(page_title="Fraud detection dashboard", layout="wide")
st.title("Fraud detection dashboard")
st.caption("Review the held-out model results and try a sample transaction score.")

with st.sidebar:
    st.header("Dashboard controls")
    api_url = st.text_input(
        "API address", value="http://127.0.0.1:8001", key="fraud_api_address"
    ).rstrip("/")
    selected_type = st.selectbox(
        "Transaction type to view",
        ["All types", "CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"],
    )
    st.markdown(f"[Open API docs]({api_url}/docs)")

if METRICS_PATH.exists():
    with METRICS_PATH.open(encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)

    if all(key in metrics for key in ["test_transactions", "fraud_cases", "fraud_rate"]):
        with st.container(horizontal=True):
            st.metric("Test transactions", f"{metrics['test_transactions']:,}", border=True)
            st.metric("Fraud cases", f"{metrics['fraud_cases']:,}", border=True)
            st.metric("Fraud rate", f"{metrics['fraud_rate']:.2%}", border=True)
            st.metric(
                "Tabular model average precision",
                f"{metrics['tabular_test_average_precision']:.4f}",
                border=True,
            )

        fraud_by_type = pd.DataFrame(metrics.get("fraud_by_type", []))
        if not fraud_by_type.empty:
            if selected_type != "All types":
                fraud_by_type = fraud_by_type[fraud_by_type["type"] == selected_type]
            fraud_by_type = fraud_by_type.sort_values("fraud_cases", ascending=False)

            with st.container(border=True):
                st.subheader("Fraud cases by transaction type")
                st.bar_chart(
                    fraud_by_type,
                    x="type",
                    y="fraud_cases",
                    alt="Fraud transaction counts by transaction type in the test period",
                )
                st.dataframe(
                    fraud_by_type[["type", "transactions", "fraud_cases", "fraud_rate"]],
                    column_config={
                        "type": "Transaction type",
                        "transactions": st.column_config.NumberColumn("Transactions", format="localized"),
                        "fraud_cases": st.column_config.NumberColumn("Fraud cases", format="localized"),
                        "fraud_rate": st.column_config.NumberColumn("Fraud rate", format="percent"),
                    },
                    hide_index=True,
                    alt="Transaction and fraud counts by transaction type",
                )

        with st.container(border=True):
            st.subheader("Model scores for the full test period")
            score_table = pd.DataFrame(
                {
                    "Model": ["Tabular XGBoost", "XGBoost with account history"],
                    "Average precision": [
                        metrics["tabular_test_average_precision"],
                        metrics["graph_test_average_precision"],
                    ],
                }
            )
            st.dataframe(
                score_table,
                column_config={
                    "Average precision": st.column_config.NumberColumn(format="%.4f"),
                },
                hide_index=True,
                alt="Final test average precision for the two models",
            )
            st.caption("The API uses tabular XGBoost because it scored slightly higher on this test period.")
    else:
        st.info("Refresh the dashboard data by running the updated save-model cell in notebook 04.")
else:
    st.info("Run the save-model cell in notebook 04 to create the dashboard results file.")

with st.container(border=True):
    st.subheader("Try a transaction score")
    st.write("Enter sample transaction details. The API returns a risk score and applies your review threshold.")

    with st.form("transaction_form"):
        input_columns = st.columns(3)
        step = input_columns[0].number_input("Step", min_value=1, value=1, step=1)
        transaction_type = input_columns[1].selectbox(
            "Transaction type", ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
        )
        threshold = input_columns[2].slider("Review threshold", 0.0, 1.0, 0.5, 0.05)

        input_columns = st.columns(2)
        amount = input_columns[0].number_input("Amount", min_value=0.0, value=1000.0, step=100.0)
        oldbalance_org = input_columns[1].number_input("Sender balance before", min_value=0.0, value=2000.0, step=100.0)
        input_columns = st.columns(2)
        newbalance_orig = input_columns[0].number_input("Sender balance after", min_value=0.0, value=1000.0, step=100.0)
        oldbalance_dest = input_columns[1].number_input("Receiver balance before", min_value=0.0, value=0.0, step=100.0)
        newbalance_dest = st.number_input("Receiver balance after", min_value=0.0, value=1000.0, step=100.0)
        submitted = st.form_submit_button("Get fraud risk score", type="primary")

if submitted:
    transaction = {
        "step": int(step),
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalance_org,
        "newbalanceOrig": newbalance_orig,
        "oldbalanceDest": oldbalance_dest,
        "newbalanceDest": newbalance_dest,
    }
    try:
        response = requests.post(
            f"{api_url}/predict",
            params={"threshold": threshold},
            json=transaction,
            timeout=10,
        )
        response.raise_for_status()
        prediction = response.json()
        st.metric("Fraud risk score", f"{prediction['fraud_score']:.2%}")
        if prediction["flagged_for_review"]:
            st.warning(prediction["message"], title="Review suggested")
        else:
            st.success(prediction["message"], title="Below the review threshold")
    except requests.RequestException as error:
        st.error(f"Could not reach the API at {api_url}. Start the API first. Details: {error}")

st.caption("Educational demo using PaySim. A model score supports review; it is not a final fraud decision.")
