import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.metrics import confusion_matrix, recall_score, precision_score, roc_auc_score

st.set_page_config(page_title="Credit Card Fraud Dashboard", layout="wide")
st.title("Credit Card Fraud Detection — Dynamic Dashboard")

@st.cache_data
def load_data():
    return pd.read_csv("fraud_test_predictions.csv")

df = load_data()

st.sidebar.header("Control Panel")
threshold = st.sidebar.slider("Fraud Decision Threshold", 0.05, 0.95, 0.50, 0.05)
categories = st.sidebar.multiselect(
    "Merchant Category",
    options=sorted(df["merchant_category"].unique()),
    default=sorted(df["merchant_category"].unique())
)

filtered = df[df["merchant_category"].isin(categories)].copy()
filtered["predicted"] = (filtered["fraud_prob"] >= threshold).astype(int)

c1, c2, c3, c4 = st.columns(4)
recall = recall_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
precision = precision_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
roc_auc = roc_auc_score(filtered["is_fraud"], filtered["fraud_prob"]) if filtered["is_fraud"].nunique() > 1 else 0.0
prevented_amt = filtered[(filtered["is_fraud"] == 1) & (filtered["predicted"] == 1)]["amount"].sum()

c1.metric("Transactions", f"{len(filtered):,}")
c2.metric("Fraud Catch Rate (Recall)", f"{recall:.1%}")
c3.metric("Alert Accuracy (Precision)", f"{precision:.1%}")
c4.metric("Fraud $ Prevented", f"${prevented_amt:,.2f}")
st.caption(f"ROC-AUC: {roc_auc:.4f} | Threshold: {threshold:.2f}")

left, right = st.columns(2)
with left:
    cm = confusion_matrix(filtered["is_fraud"], filtered["predicted"], labels=[0, 1])
    fig_cm = ff.create_annotated_heatmap(
        z=cm,
        x=["Pred: Normal", "Pred: Fraud"],
        y=["Actual: Normal", "Actual: Fraud"],
        colorscale="Blues"
    )
    fig_cm.update_layout(title=f"Confusion Matrix (Threshold = {threshold:.2f})")
    st.plotly_chart(fig_cm, use_container_width=True)

with right:
    fig_scatter = px.scatter(
        filtered,
        x="velocity_last_24h",
        y="amount",
        color=filtered["is_fraud"].map({0: "Normal", 1: "Fraud"}),
        hover_data=["device_trust_score", "transaction_hour", "fraud_prob"],
        title="Amount vs. 24h Velocity (Fraud Hotspots)"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

st.subheader("Top High-Risk Transactions")
st.dataframe(
    filtered.sort_values("fraud_prob", ascending=False).head(20),
    use_container_width=True
)
