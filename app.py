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

# Normalize column names
df.columns = [c.strip() for c in df.columns]
prob_candidates = ["fraud_prob", "fraud_probability", "y_proba", "probability", "pred_prob"]
prob_col = next((c for c in prob_candidates if c in df.columns), None)

if prob_col is None:
    st.error("`fraud_test_predictions.csv` ထဲမှာ probability column မတွေ့ပါဘူး။")
    st.write("ရှိနေတဲ့ Columns:", list(df.columns))
    st.stop()

st.sidebar.header("Control Panel")
threshold = st.sidebar.slider("Fraud Decision Threshold", 0.05, 0.95, 0.50, 0.05)

if "merchant_category" in df.columns:
    categories = st.sidebar.multiselect(
        "Merchant Category",
        options=sorted(df["merchant_category"].dropna().unique()),
        default=sorted(df["merchant_category"].dropna().unique()),
    )
    filtered = df[df["merchant_category"].isin(categories)].copy()
else:
    filtered = df.copy()

filtered["predicted"] = (filtered[prob_col] >= threshold).astype(int)

c1, c2, c3, c4 = st.columns(4)
has_actual = "is_fraud" in filtered.columns

if has_actual:
    recall = recall_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
    precision = precision_score(filtered["is_fraud"], filtered["predicted"], zero_division=0)
    roc_auc = roc_auc_score(filtered["is_fraud"], filtered[prob_col]) if filtered["is_fraud"].nunique() > 1 else 0.0
    prevented_amt = filtered[(filtered["is_fraud"] == 1) & (filtered["predicted"] == 1)]["amount"].sum() if "amount" in filtered.columns else 0.0
    c1.metric("Transactions", f"{len(filtered):,}")
    c2.metric("Fraud Catch Rate (Recall)", f"{recall:.1%}")
    c3.metric("Alert Accuracy (Precision)", f"{precision:.1%}")
    c4.metric("Fraud $ Prevented", f"${prevented_amt:,.2f}")
    st.caption(f"ROC-AUC: {roc_auc:.4f} | Threshold: {threshold:.2f} | Prob Col: `{prob_col}`")
else:
    c1.metric("Transactions", f"{len(filtered):,}")
    c2.metric("Flagged Fraud", f"{int(filtered['predicted'].sum()):,}")
    c3.metric("Avg Risk", f"{filtered[prob_col].mean():.1%}")
    c4.metric("Threshold", f"{threshold:.2f}")

left, right = st.columns(2)
with left:
    if has_actual:
        cm = confusion_matrix(filtered["is_fraud"], filtered["predicted"], labels=[0, 1])
        fig_cm = ff.create_annotated_heatmap(
            z=cm,
            x=["Pred: Normal", "Pred: Fraud"],
            y=["Actual: Normal", "Actual: Fraud"],
            colorscale="Blues",
        )
        fig_cm.update_layout(title=f"Confusion Matrix (Threshold = {threshold:.2f})")
        st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.info("`is_fraud` column မပါတဲ့အတွက် Confusion Matrix ကို ခေတ္တဝှက်ထားပါတယ်။")

with right:
    if {"velocity_last_24h", "amount"}.issubset(filtered.columns):
        color_col = filtered["is_fraud"].map({0: "Normal", 1: "Fraud"}) if has_actual else filtered["predicted"]
        hover_cols = [c for c in ["device_trust_score", "transaction_hour", prob_col] if c in filtered.columns]
        fig_scatter = px.scatter(
            filtered,
            x="velocity_last_24h",
            y="amount",
            color=color_col,
            hover_data=hover_cols,
            title="Amount vs. 24h Velocity (Fraud Hotspots)",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

st.subheader("Top High-Risk Transactions")
st.dataframe(filtered.sort_values(prob_col, ascending=False).head(20), use_container_width=True)
